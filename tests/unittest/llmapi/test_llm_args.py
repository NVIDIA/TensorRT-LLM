# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import math
import re
import tempfile
from collections import defaultdict
from dataclasses import is_dataclass
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated, Any, ClassVar, Literal, get_args, get_origin
from unittest.mock import create_autospec, patch

import click
import pytest
import torch
import yaml
from pydantic import BaseModel, TypeAdapter, ValidationError
from transformers import PretrainedConfig
from utils.llm_data import llm_models_root

import tensorrt_llm._torch.pyexecutor.model_loader as model_loader_mod
import tensorrt_llm.bindings.executor as tle
import tensorrt_llm.llmapi as public_llmapi
import tensorrt_llm.llmapi.llm_args as llm_args_mod
from tensorrt_llm import LLM as TorchLLM
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models.checkpoints.hf.checkpoint_loader import \
    HfCheckpointLoader
from tensorrt_llm._torch.models.modeling_gemma3 import Gemma3ForCausalLM
from tensorrt_llm._torch.models.modeling_llama import LlamaForCausalLM
from tensorrt_llm._torch.models.modeling_qwen3 import Qwen3ForCausalLM
from tensorrt_llm._torch.peft.lora.config import LoraConfig
from tensorrt_llm._torch.pyexecutor.runtime_hooks import (DFlashRuntimePolicy,
                                                          RuntimeHooks)
from tensorrt_llm._torch.virtual_memory import RestoreMode
from tensorrt_llm.checkpoint_format import CheckpointFormat
from tensorrt_llm.commands.serve import get_llm_args, is_non_default_or_required
from tensorrt_llm.commands.serve import main as serve_main
from tensorrt_llm.llmapi import CapacitySchedulerPolicy, SchedulerConfig
# fmt: off
from tensorrt_llm.llmapi.llm_args import (BaseLlmArgs, BlockReuseConfig,
                                          CacheTransceiverConfig, CalibConfig,
                                          CheckpointIOPolicy,
                                          ContextChunkingPolicy, CpConfig,
                                          CudaGraphConfig,
                                          DecodeCudaGraphConfig,
                                          DecodingBaseConfig,
                                          DeepSeekSparseAttentionConfig,
                                          DeepSeekV4SparseAttentionConfig,
                                          DFlashDecodingConfig,
                                          DSparkDecodingConfig, DwdpConfig,
                                          DynamicBatchConfig,
                                          Eagle3DecodingConfig,
                                          EagleDecodingConfig,
                                          EncodeCudaGraphConfig,
                                          ExecutorMemoryType, KvCacheConfig,
                                          MambaStateConfig,
                                          MoeAdaptiveLoadBalancerConfig,
                                          MoeConfig, MoeLoadBalancerConfig,
                                          MoePerLayerDynamicLoadBalancerConfig,
                                          MTPDecodingConfig, MultimodalConfig,
                                          MultimodalEncoderCudaGraphConfig,
                                          NGramDecodingConfig, PeftCacheConfig,
                                          PrefillCudaGraphBackend, PybindMirror,
                                          RayPlacementConfig,
                                          SkipSoftmaxAttentionConfig,
                                          SleepConfig,
                                          SparseKvCacheOffloadConfig,
                                          SpeculativeConfig, StrictBaseModel,
                                          TorchCompileConfig, TorchLlmArgs,
                                          UserProvidedDecodingConfig,
                                          auto_moe_backend_for_load_balancer,
                                          update_llm_args_with_extra_dict,
                                          update_llm_args_with_extra_options)
# fmt: on
from tensorrt_llm.llmapi.llm_utils import (_resolve_kv_cache_manager_v2_auto,
                                           _resolve_transceiver_runtime_auto,
                                           apply_model_defaults_to_llm_args)
from tensorrt_llm.llmapi.mm_encoder import MultimodalEncoder
from tensorrt_llm.llmapi.utils import print_traceback_on_error
from tensorrt_llm.mapping import CpType
from tensorrt_llm.models.modeling_utils import LayerQuantConfig, QuantConfig

from .model_paths import llama_model_path


@pytest.mark.cpu_only
def test_generation_config_mode_defaults_and_validation() -> None:
    assert TorchLlmArgs(model=llama_model_path).generation_config == "trtllm"
    assert (TorchLlmArgs(model=llama_model_path,
                         generation_config="auto").generation_config == "auto")

    with pytest.raises(ValidationError, match="generation_config"):
        TorchLlmArgs(model=llama_model_path, generation_config="invalid")


@pytest.mark.cpu_only
def test_iter_perf_stats_interval_defaults_and_validation() -> None:
    assert TorchLlmArgs(model=llama_model_path).iter_perf_stats_interval == 1
    args = TorchLlmArgs(model=llama_model_path,
                        enable_iter_perf_stats=True,
                        iter_perf_stats_interval=16)
    assert args.iter_perf_stats_interval == 16

    for invalid in (0, -1):
        with pytest.raises(ValidationError, match="iter_perf_stats_interval"):
            TorchLlmArgs(model=llama_model_path,
                         iter_perf_stats_interval=invalid)


@pytest.mark.cpu_only
def test_checkpoint_format_accepts_builtin_and_custom_strings() -> None:
    assert public_llmapi.CheckpointFormat is CheckpointFormat
    # A built-in format string becomes the enum member with that value.
    # "mistral" is not the member name MISTRAL, so this checks a value lookup.
    args = TorchLlmArgs(model=llama_model_path, checkpoint_format="mistral")
    assert args.checkpoint_format is CheckpointFormat.MISTRAL
    assert json.loads(args.model_dump_json(include={"checkpoint_format"})) == {
        "checkpoint_format": "mistral"
    }
    # A custom registered format stays a plain string.
    args = TorchLlmArgs(model=llama_model_path,
                        checkpoint_format="custom_format")
    assert type(args.checkpoint_format) is str
    assert args.checkpoint_format == "custom_format"
    # A value that is not a string is still rejected.
    with pytest.raises(ValidationError, match="checkpoint_format"):
        TorchLlmArgs(model=llama_model_path, checkpoint_format=123)


@pytest.mark.cpu_only
@pytest.mark.parametrize("policy", list(CheckpointIOPolicy))
@pytest.mark.parametrize("as_string", [False, True])
def test_checkpoint_io_policy_defaults_to_auto_and_accepts_supported_values(
        policy: CheckpointIOPolicy, as_string: bool) -> None:
    assert public_llmapi.CheckpointIOPolicy is CheckpointIOPolicy
    assert TorchLlmArgs(
        model=llama_model_path).checkpoint_io_policy is CheckpointIOPolicy.AUTO
    args = TorchLlmArgs(
        model=llama_model_path,
        checkpoint_io_policy=policy.value if as_string else policy)
    assert args.checkpoint_io_policy is policy
    assert json.loads(
        args.model_dump_json(include={"checkpoint_io_policy"})) == {
            "checkpoint_io_policy": policy.value
        }
    # The default checkpoint format is the enum member, not a plain string.
    assert args.checkpoint_format is CheckpointFormat.HF


@pytest.mark.cpu_only
def test_checkpoint_io_policy_rejects_unknown_value() -> None:
    with pytest.raises(ValidationError, match="checkpoint_io_policy"):
        TorchLlmArgs(model=llama_model_path, checkpoint_io_policy="unknown")


@pytest.mark.cpu_only
@pytest.mark.parametrize("kwargs", [
    {
        "load_format": "DUMMY"
    },
    {
        "checkpoint_format": "MX"
    },
    {
        "checkpoint_loader": object()
    },
    {
        "model_kwargs": {
            "num_hidden_layers": 1
        }
    },
])
def test_model_streamer_policy_rejects_incompatible_config(
        kwargs: dict[str, object]) -> None:
    with pytest.raises(ValidationError,
                       match="checkpoint_io_policy='model_streamer'"):
        TorchLlmArgs(model=llama_model_path,
                     checkpoint_io_policy="model_streamer",
                     **kwargs)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("model_kwargs", "expected"),
    [
        (None, False),
        ({}, False),
        ({
            "unrelated_override": 1
        }, False),
        ({
            "num_hidden_layers": 1
        }, True),
    ],
)
def test_is_partial_model_loading(model_kwargs: dict[str, Any] | None,
                                  expected: bool) -> None:
    args = TorchLlmArgs(model=llama_model_path, model_kwargs=model_kwargs)

    assert args.is_partial_model_loading is expected
    assert "is_partial_model_loading" not in args.model_dump()


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "kwargs",
    [
        {
            "checkpoint_format": "MX"
        },
        {
            "checkpoint_loader": HfCheckpointLoader()
        },
        {
            "load_format": "dummy"
        },
    ],
)
def test_rank_striped_checkpoint_io_accepts_best_effort_config(
        kwargs: dict[str, Any]) -> None:
    args = TorchLlmArgs(
        model=llama_model_path,
        checkpoint_io_policy="rank_striped_read_ahead",
        **kwargs,
    )
    assert args.checkpoint_io_policy == "rank_striped_read_ahead"


@pytest.mark.cpu_only
def test_MTPDecodingConfig_default_draft_len_is_not_user_set():
    config = MTPDecodingConfig()

    # Unset max_draft_len stays None (the "use the model's
    # num_nextn_predict_layers" sentinel) until resolved at model load.
    assert config.max_draft_len is None
    assert config.max_total_draft_tokens is None
    assert "max_draft_len" not in config.model_fields_set

    explicit_config = MTPDecodingConfig(max_draft_len=1)
    assert explicit_config.max_draft_len == 1
    assert explicit_config.max_total_draft_tokens == 1
    assert "max_draft_len" in explicit_config.model_fields_set


@pytest.mark.cpu_only
class TestDecodingBaseConfigMoeBackend:

    def test_defaults_to_none(self) -> None:
        config = DecodingBaseConfig()

        assert config.moe_backend is None
        assert config.model_dump()["moe_backend"] is None

    @pytest.mark.parametrize(
        "moe_backend",
        [None, *get_args(MoeConfig.model_fields["backend"].annotation)],
    )
    def test_accepts_every_moe_backend(self, moe_backend: str | None) -> None:
        config = DecodingBaseConfig(moe_backend=moe_backend)

        assert config.moe_backend == moe_backend

    @pytest.mark.parametrize("moe_backend", ["INVALID", "cutlass", 0])
    def test_rejects_invalid_moe_backend(self, moe_backend: object) -> None:
        with pytest.raises(ValidationError, match="moe_backend"):
            DecodingBaseConfig(moe_backend=moe_backend)

    def test_model_dump_and_yaml_parsing(self) -> None:
        config = MTPDecodingConfig(max_draft_len=1, moe_backend="CUTLASS")

        assert config.model_dump()["moe_backend"] == "CUTLASS"

        yaml_config = yaml.safe_load("""
decoding_type: MTP
max_draft_len: 1
moe_backend: TRTLLM
""")
        restored = TypeAdapter(SpeculativeConfig).validate_python(yaml_config)

        assert isinstance(restored, MTPDecodingConfig)
        assert restored.moe_backend == "TRTLLM"
        assert restored.model_dump()["moe_backend"] == "TRTLLM"

    def test_accepts_explicit_vanilla_mtp_override(self) -> None:
        spec_config = MTPDecodingConfig(max_draft_len=1,
                                        moe_backend="CUTLASS",
                                        use_mtp_vanilla=True)

        llm_args = TorchLlmArgs(model=llama_model_path,
                                speculative_config=spec_config)

        assert llm_args.speculative_config.moe_backend == "CUTLASS"

    def test_defers_checkpoint_dependent_mtp_eagle_override_validation(
            self) -> None:
        spec_config = MTPDecodingConfig(max_draft_len=1, moe_backend="CUTLASS")

        llm_args = TorchLlmArgs(model=llama_model_path,
                                speculative_config=spec_config)

        assert llm_args.speculative_config.moe_backend == "CUTLASS"

    def test_ignores_override_without_neural_drafter(self) -> None:
        spec_config = NGramDecodingConfig(max_draft_len=1,
                                          moe_backend="CUTLASS")

        llm_args = TorchLlmArgs(model=llama_model_path,
                                speculative_config=spec_config)

        assert llm_args.speculative_config.moe_backend == "CUTLASS"


@pytest.mark.cpu_only
class TestMoeConfigPerLayerDynamicEplb:

    @staticmethod
    def _per_layer_dynamic() -> dict[str, object]:
        return {"mode": "per_layer_dynamic", "num_slots": 72}

    @pytest.mark.parametrize("backend", ["CUTLASS", "DEEPGEMM"])
    def test_rejects_explicit_incompatible_backend(self, backend: str) -> None:
        with pytest.raises(ValidationError,
                           match=r"EPLB requires backend='MEGAMOE_CUTEDSL'"):
            MoeConfig(backend=backend, load_balancer=self._per_layer_dynamic())

    @pytest.mark.parametrize(
        "load_balancer, backend",
        [
            (None, "AUTO"),
            ({
                "num_slots": 72
            }, "AUTO"),
            ({
                "mode": "per_layer_dynamic",
                "num_slots": 72
            }, "MEGAMOE_CUTEDSL"),
        ],
        ids=["none", "standard", "per_layer_dynamic"],
    )
    def test_auto_backend_follows_the_load_balancer(self,
                                                    load_balancer: dict | None,
                                                    backend: str) -> None:
        """The rule drafts sharing the target's balancer resolve AUTO by."""
        config = MoeConfig(load_balancer=load_balancer)

        assert auto_moe_backend_for_load_balancer(
            config.load_balancer) == backend
        assert config.backend == backend

    @pytest.mark.parametrize("backend", [None, "AUTO", "MEGAMOE_CUTEDSL"])
    def test_resolves_auto_and_accepts_compatible_backend(
            self, backend: str | None) -> None:
        kwargs = {} if backend is None else {"backend": backend}

        config = MoeConfig(load_balancer=self._per_layer_dynamic(), **kwargs)

        assert isinstance(config.load_balancer,
                          MoePerLayerDynamicLoadBalancerConfig)
        assert config.backend == "MEGAMOE_CUTEDSL"
        assert config.load_balancer.auxiliary_sms == 4
        assert config.load_balancer.helper_slot_mode == "shared_banks"

    @pytest.mark.parametrize(
        "num_experts, message",
        [
            pytest.param(0, "must be positive", id="zero-experts"),
            pytest.param(65, "must be divisible", id="non-divisible-experts"),
            pytest.param(72, "must exceed", id="no-helper-capacity"),
            pytest.param(80, "must exceed", id="negative-helper-capacity"),
        ],
    )
    def test_validates_physical_slot_capacity_after_setup(
            self, num_experts: int, message: str) -> None:
        config = MoePerLayerDynamicLoadBalancerConfig(num_slots=72)
        config.setup(ep_rank=0, ep_size=8)

        with pytest.raises(ValueError, match=message):
            config.validate_expert_capacity(num_experts)

    def test_accepts_positive_helper_capacity_after_setup(self) -> None:
        config = MoePerLayerDynamicLoadBalancerConfig(num_slots=72)
        config.setup(ep_rank=0, ep_size=8)

        config.validate_expert_capacity(num_experts=64)
        assert config.num_local_slots == 9

    def test_expert_capacity_requires_setup(self) -> None:
        config = MoePerLayerDynamicLoadBalancerConfig(num_slots=72)
        with pytest.raises(ValueError, match=r"Call setup\(\)"):
            config.validate_expert_capacity(num_experts=64)

    def test_legacy_dictionary_defaults_to_standard_mode(self) -> None:
        config = MoeConfig(
            backend="CUTLASS",
            load_balancer={
                "num_slots": 64,
                "layer_updates_per_iter": 2
            },
        )

        assert isinstance(config.load_balancer, MoeLoadBalancerConfig)
        assert config.load_balancer.mode == "standard"
        assert config.load_balancer.layer_updates_per_iter == 2
        assert config.backend == "CUTLASS"

    @pytest.mark.parametrize("field", ["num_slots", "auxiliary_sms"])
    def test_per_layer_dynamic_positive_fields(self, field: str) -> None:
        values = self._per_layer_dynamic()
        values[field] = 0
        with pytest.raises(ValidationError, match=field):
            MoeConfig(load_balancer=values)

    @pytest.mark.parametrize("auxiliary_sms", [1, 8])
    def test_per_layer_dynamic_accepts_other_auxiliary_sm_budgets(
            self, auxiliary_sms: int) -> None:
        values = self._per_layer_dynamic()
        values["auxiliary_sms"] = auxiliary_sms
        config = MoeConfig(load_balancer=values)
        assert isinstance(config.load_balancer,
                          MoePerLayerDynamicLoadBalancerConfig)
        assert config.load_balancer.auxiliary_sms == auxiliary_sms

    def test_per_layer_dynamic_rejects_more_than_fused_copy_sm_limit(
            self) -> None:
        values = self._per_layer_dynamic()
        values["auxiliary_sms"] = 9
        with pytest.raises(ValidationError, match="auxiliary_sms"):
            MoeConfig(load_balancer=values)

    @pytest.mark.parametrize("mode", ["per_layer_resident", "shared_banks"])
    def test_per_layer_dynamic_accepts_helper_slot_modes(self,
                                                         mode: str) -> None:
        values = self._per_layer_dynamic()
        values["helper_slot_mode"] = mode
        config = MoeConfig(load_balancer=values)
        assert isinstance(config.load_balancer,
                          MoePerLayerDynamicLoadBalancerConfig)
        assert config.load_balancer.helper_slot_mode == mode

    def test_per_layer_dynamic_rejects_unknown_helper_slot_mode(self) -> None:
        values = self._per_layer_dynamic()
        values["helper_slot_mode"] = "per_layer"
        with pytest.raises(ValidationError, match="helper_slot_mode"):
            MoeConfig(load_balancer=values)

    def test_standard_mode_rejects_helper_slot_mode(self) -> None:
        with pytest.raises(ValidationError, match="helper_slot_mode"):
            MoeConfig(backend="CUTLASS",
                      load_balancer={
                          "mode": "standard",
                          "num_slots": 64,
                          "helper_slot_mode": "shared_banks",
                      })

    def test_planner_defaults_to_halo_q(self) -> None:
        config = MoeConfig(load_balancer=self._per_layer_dynamic())
        assert isinstance(config.load_balancer,
                          MoePerLayerDynamicLoadBalancerConfig)
        assert config.load_balancer.planner == "halo_q"

    def test_accepts_halo_r_planner(self) -> None:
        values = self._per_layer_dynamic()
        values["planner"] = "halo_r"
        values["helper_slot_mode"] = "shared_banks"
        config = MoeConfig(load_balancer=values)
        assert isinstance(config.load_balancer,
                          MoePerLayerDynamicLoadBalancerConfig)
        assert config.load_balancer.planner == "halo_r"
        assert config.backend == "MEGAMOE_CUTEDSL"

    @pytest.mark.parametrize("mode",
                             [None, "per_layer_resident", "shared_banks"])
    def test_halo_r_accepts_both_helper_slot_modes(self,
                                                   mode: str | None) -> None:
        values = self._per_layer_dynamic()
        values["planner"] = "halo_r"
        if mode is not None:
            values["helper_slot_mode"] = mode
        config = MoePerLayerDynamicLoadBalancerConfig(**values)
        # HALO-R keeps its helper experts resident unless the user picks a mode.
        assert config.helper_slot_mode == (mode or "per_layer_resident")
        assert ("helper_slot_mode" in config.model_fields_set) == (mode
                                                                   is not None)

    @pytest.mark.parametrize("planner", [None, "halo_q"])
    @pytest.mark.parametrize("mode",
                             [None, "per_layer_resident", "shared_banks"])
    def test_halo_q_helper_slot_mode_defaults_to_shared_banks(
            self, planner: str | None, mode: str | None) -> None:
        values = self._per_layer_dynamic()
        if planner is not None:
            values["planner"] = planner
        if mode is not None:
            values["helper_slot_mode"] = mode
        config = MoePerLayerDynamicLoadBalancerConfig(**values)
        assert config.planner == "halo_q"
        assert config.helper_slot_mode == (mode or "shared_banks")

    # The planner rejection tests build the config directly: MoeConfig
    # re-raises a load-balancer error with only the input dictionary in its
    # message, which would hide the reason these tests check.
    _AT_LEAST_1 = "Input should be greater than or equal to 1"
    _AT_MOST_16 = "Input should be less than or equal to 16"

    @pytest.mark.parametrize("planner, auxiliary_sms, error", [
        pytest.param("halo_q", 0, _AT_LEAST_1, id="halo-q-0"),
        pytest.param("halo_q", 1, None, id="halo-q-1"),
        pytest.param("halo_q", 4, None, id="halo-q-4"),
        pytest.param("halo_q", 8, None, id="halo-q-8"),
        pytest.param(
            "halo_q",
            9,
            "`planner: halo_q` supports `auxiliary_sms` up to 8; got 9.",
            id="halo-q-9"),
        pytest.param(
            "halo_q",
            16,
            "`planner: halo_q` supports `auxiliary_sms` up to 8; got 16.",
            id="halo-q-16"),
        pytest.param("halo_r", 0, _AT_LEAST_1, id="halo-r-0"),
        pytest.param("halo_r", 2, None, id="halo-r-2"),
        pytest.param("halo_r", 4, None, id="halo-r-4"),
        pytest.param("halo_r", 12, None, id="halo-r-12"),
        pytest.param("halo_r", 16, None, id="halo-r-16"),
        pytest.param("halo_r", 17, _AT_MOST_16, id="halo-r-17"),
    ])
    def test_auxiliary_sm_limit_follows_the_planner(self, planner: str,
                                                    auxiliary_sms: int,
                                                    error: str | None) -> None:
        values = self._per_layer_dynamic()
        values.update(planner=planner,
                      helper_slot_mode="shared_banks",
                      auxiliary_sms=auxiliary_sms)
        if error is None:
            config = MoePerLayerDynamicLoadBalancerConfig(**values)
            assert config.auxiliary_sms == auxiliary_sms
        else:
            # The full reason, not the field name that pydantic echoes with any input.
            with pytest.raises(ValidationError, match=re.escape(error)):
                MoePerLayerDynamicLoadBalancerConfig(**values)

    def test_halo_r_requires_two_auxiliary_sms(self) -> None:
        values = self._per_layer_dynamic()
        values.update(planner="halo_r",
                      helper_slot_mode="shared_banks",
                      auxiliary_sms=1)
        with pytest.raises(ValidationError,
                           match="requires `auxiliary_sms` >= 2; got 1"):
            MoePerLayerDynamicLoadBalancerConfig(**values)

    @pytest.mark.parametrize("planner, default", [
        pytest.param(None, 4, id="planner-unset"),
        pytest.param("halo_q", 4, id="halo-q"),
        pytest.param("halo_r", 16, id="halo-r"),
    ])
    def test_auxiliary_sm_default_follows_the_planner(self, planner: str | None,
                                                      default: int) -> None:
        values = self._per_layer_dynamic()
        if planner is not None:
            values["planner"] = planner
        direct = MoePerLayerDynamicLoadBalancerConfig(**values)
        config = MoeConfig(load_balancer=values)
        assert direct.auxiliary_sms == default
        assert isinstance(config.load_balancer,
                          MoePerLayerDynamicLoadBalancerConfig)
        assert config.load_balancer.auxiliary_sms == default
        # Either planner's default leaves the field unset.
        assert "auxiliary_sms" not in direct.model_fields_set

    def test_resolved_halo_r_default_follows_a_new_planner(self) -> None:
        values = self._per_layer_dynamic()
        values["planner"] = "halo_r"
        resolved = MoePerLayerDynamicLoadBalancerConfig(**values)
        assert resolved.auxiliary_sms == 16

        dumped = resolved.model_dump(exclude_unset=True)
        dumped["planner"] = "halo_q"

        assert MoePerLayerDynamicLoadBalancerConfig(**dumped).auxiliary_sms == 4

    def test_halo_r_yaml_defaults_to_sixteen_auxiliary_sms(
            self, tmp_path: Path) -> None:
        config_path = tmp_path / "eplb.yaml"
        config_path.write_text(
            "mode: per_layer_dynamic\nnum_slots: 72\nplanner: halo_r\n")

        config = MoeConfig(load_balancer=str(config_path))

        assert isinstance(config.load_balancer,
                          MoePerLayerDynamicLoadBalancerConfig)
        assert config.load_balancer.planner == "halo_r"
        assert config.load_balancer.auxiliary_sms == 16

    def test_rejects_unknown_planner(self) -> None:
        values = self._per_layer_dynamic()
        values["planner"] = "halo_m"
        with pytest.raises(ValidationError,
                           match=r"planner\n\s+Input should be 'halo_q' or "
                           r"'halo_r'"):
            MoePerLayerDynamicLoadBalancerConfig(**values)

    @pytest.mark.parametrize(
        "num_slots, valid",
        [
            pytest.param(392, True, id="one-helper"),
            pytest.param(416, True, id="four-helpers"),
            pytest.param(424, False, id="five-helpers"),
        ],
    )
    def test_halo_r_limits_helper_slots(self, num_slots: int,
                                        valid: bool) -> None:
        config = MoePerLayerDynamicLoadBalancerConfig(
            num_slots=num_slots,
            planner="halo_r",
            helper_slot_mode="shared_banks")
        config.setup(ep_rank=0, ep_size=8)
        if valid:
            config.validate_expert_capacity(num_experts=384)
        else:
            with pytest.raises(ValueError, match="at most 4 helper slots"):
                config.validate_expert_capacity(num_experts=384)

    @pytest.mark.parametrize(
        "ep_size, num_experts, message",
        [
            pytest.param(6, 384, None, id="even-ep"),
            pytest.param(3, 384, "even EP size", id="odd-ep"),
            pytest.param(64, 384, "even EP size", id="ep-above-32"),
            pytest.param(32,
                         96,
                         "at least 4 experts per EP rank",
                         id="three-experts-per-rank"),
        ],
    )
    def test_halo_r_limits_ep_geometry(self, ep_size: int, num_experts: int,
                                       message: str | None) -> None:
        config = MoePerLayerDynamicLoadBalancerConfig(
            num_slots=num_experts + ep_size,
            planner="halo_r",
            helper_slot_mode="shared_banks")
        config.setup(ep_rank=0, ep_size=ep_size)
        if message is None:
            config.validate_expert_capacity(num_experts=num_experts)
        else:
            with pytest.raises(ValueError, match=message):
                config.validate_expert_capacity(num_experts=num_experts)

    def test_halo_q_keeps_larger_helper_capacity(self) -> None:
        config = MoePerLayerDynamicLoadBalancerConfig(num_slots=424)
        config.setup(ep_rank=0, ep_size=8)
        config.validate_expert_capacity(num_experts=384)

    @pytest.mark.parametrize("helper_slot_mode",
                             ["per_layer_resident", "shared_banks"])
    def test_per_layer_dynamic_disables_decode_cuda_graph(
            self, helper_slot_mode: str) -> None:
        args = TorchLlmArgs(model=llama_model_path,
                            moe_config={
                                "load_balancer":
                                dict(self._per_layer_dynamic(),
                                     helper_slot_mode=helper_slot_mode)
                            })
        assert args.prefill_cuda_graph_backend == PrefillCudaGraphBackend.DISABLED
        assert args.cuda_graph_config is None

    @pytest.mark.parametrize("prefill_options", [
        {
            "prefill_cuda_graph_backend": PrefillCudaGraphBackend.PIECEWISE
        },
        {
            "torch_compile_config": {
                "enable_piecewise_cuda_graph": True
            }
        },
    ])
    def test_per_layer_dynamic_rejects_piecewise_prefill(
            self, prefill_options: dict) -> None:
        with pytest.raises(ValidationError,
                           match="piecewise prefill CUDA graphs"):
            TorchLlmArgs(
                model=llama_model_path,
                moe_config={"load_balancer": self._per_layer_dynamic()},
                **prefill_options)

    @pytest.mark.parametrize(
        ("tokens", "attention_dp", "helper_slot_mode", "valid"), [
            ([8192], True, None, True),
            (None, True, None, False),
            ([], True, None, False),
            ([4096], True, None, False),
            ([4096, 8192], True, None, False),
            ([8192, 8192], True, None, False),
            ([8192], False, None, False),
            ([8192], True, "shared_banks", True),
        ])
    def test_per_layer_dynamic_breakable_prefill(self, tokens: list[int] | None,
                                                 attention_dp: bool,
                                                 helper_slot_mode: str | None,
                                                 valid: bool) -> None:
        load_balancer = self._per_layer_dynamic()
        if helper_slot_mode is not None:
            load_balancer["helper_slot_mode"] = helper_slot_mode
        options = dict(
            model=llama_model_path,
            prefill_cuda_graph_backend=PrefillCudaGraphBackend.BREAKABLE,
            prefill_capture_num_tokens=tokens,
            enable_attention_dp=attention_dp,
            moe_config={"load_balancer": load_balancer})
        if not valid:
            with pytest.raises(ValidationError,
                               match="with breakable prefill requires"):
                TorchLlmArgs(**options)
            return
        args = TorchLlmArgs(**options)
        assert args.prefill_cuda_graph_backend == PrefillCudaGraphBackend.BREAKABLE
        assert args.prefill_capture_num_tokens == tokens
        assert args.cuda_graph_config is None

    @pytest.mark.parametrize("mode", ["per_layer_resident", "shared_banks"])
    def test_halo_r_accepts_breakable_prefill_graph(self, mode: str) -> None:
        values = self._per_layer_dynamic()
        values["planner"] = "halo_r"
        values["helper_slot_mode"] = mode
        args = TorchLlmArgs(
            model=llama_model_path,
            prefill_cuda_graph_backend=PrefillCudaGraphBackend.BREAKABLE,
            moe_config={"load_balancer": values})
        assert args.prefill_cuda_graph_backend == PrefillCudaGraphBackend.BREAKABLE
        # Decode CUDA graphs stay off for every planner.
        assert args.cuda_graph_config is None

    def test_halo_r_rejects_piecewise_prefill_graph(self) -> None:
        values = self._per_layer_dynamic()
        values["planner"] = "halo_r"
        values["helper_slot_mode"] = "shared_banks"
        with pytest.raises(ValidationError, match="prefill CUDA graphs"):
            TorchLlmArgs(
                model=llama_model_path,
                prefill_cuda_graph_backend=PrefillCudaGraphBackend.PIECEWISE,
                moe_config={"load_balancer": values})

    def test_legacy_yaml_defaults_to_standard_mode(self,
                                                   tmp_path: Path) -> None:
        config_path = tmp_path / "eplb.yaml"
        config_path.write_text("num_slots: 64\nlayer_updates_per_iter: 2\n")

        args = TorchLlmArgs(
            model=llama_model_path,
            moe_config={"load_balancer": str(config_path)},
        )

        assert isinstance(args.moe_config.load_balancer, MoeLoadBalancerConfig)
        assert args.moe_config.load_balancer.mode == "standard"

    def test_per_layer_dynamic_yaml_sets_backend(self, tmp_path: Path) -> None:
        config_path = tmp_path / "eplb.yaml"
        config_path.write_text("mode: per_layer_dynamic\nnum_slots: 72\n")

        args = TorchLlmArgs(
            model=llama_model_path,
            moe_config={"load_balancer": str(config_path)},
        )

        assert isinstance(args.moe_config.load_balancer,
                          MoePerLayerDynamicLoadBalancerConfig)
        assert args.moe_config.backend == "MEGAMOE_CUTEDSL"

    def test_per_layer_dynamic_yaml_is_typed_by_moe_config_before_llm_args(
            self, tmp_path: Path) -> None:
        config_path = tmp_path / "eplb.yaml"
        config_path.write_text("mode: per_layer_dynamic\nnum_slots: 72\n")

        config = MoeConfig(load_balancer=str(config_path))

        assert isinstance(config.load_balancer,
                          MoePerLayerDynamicLoadBalancerConfig)
        assert config.backend == "MEGAMOE_CUTEDSL"

    def test_per_layer_dynamic_yaml_configures_queue_before_cuda_init(
            self, tmp_path: Path, monkeypatch) -> None:
        from tensorrt_llm.executor._load_balance_env import \
            configure_moe_launch_queues

        config_path = tmp_path / "eplb.yaml"
        config_path.write_text("mode: per_layer_dynamic\nnum_slots: 72\n")
        # The code under test writes os.environ. Seed the key first so that
        # monkeypatch records the caller's state and removes "4x" on teardown;
        # delenv alone records nothing when the key is absent.
        monkeypatch.setenv("CUDA_SCALE_LAUNCH_QUEUES", "")
        monkeypatch.delenv("CUDA_SCALE_LAUNCH_QUEUES")

        def _mock_cuda_uninitialized() -> bool:
            return False

        monkeypatch.setattr(torch.cuda, "is_initialized",
                            _mock_cuda_uninitialized)

        config = MoeConfig(load_balancer=str(config_path))
        overrides = configure_moe_launch_queues(config, {"KEEP": "value"})

        assert overrides == {
            "KEEP": "value",
            "CUDA_SCALE_LAUNCH_QUEUES": "4x",
        }
        assert isinstance(config.load_balancer,
                          MoePerLayerDynamicLoadBalancerConfig)
        assert config.load_balancer.mode == "per_layer_dynamic"
        monkeypatch.setattr(torch.cuda, "is_initialized", (lambda: True))
        assert configure_moe_launch_queues(config, overrides) == overrides

    def test_standard_yaml_does_not_configure_launch_queues(
            self, tmp_path: Path, monkeypatch) -> None:
        from tensorrt_llm.executor._load_balance_env import \
            configure_moe_launch_queues

        config_path = tmp_path / "eplb.yaml"
        config_path.write_text("num_slots: 64\nlayer_updates_per_iter: 2\n")
        monkeypatch.delenv("CUDA_SCALE_LAUNCH_QUEUES", raising=False)
        monkeypatch.setattr(torch.cuda, "is_initialized", (lambda: True))

        config = MoeConfig(load_balancer=str(config_path))
        original = {"KEEP": "value"}

        assert configure_moe_launch_queues(config, original) is original
        assert "CUDA_SCALE_LAUNCH_QUEUES" not in original

    def test_yaml_resolution_preserves_missing_file_error(
            self, tmp_path: Path) -> None:
        config_path = tmp_path / "missing.yaml"

        with pytest.raises(FileNotFoundError,
                           match=r"MoE load balancer config file not found:"):
            MoeConfig(load_balancer=str(config_path))

    def test_yaml_resolution_preserves_invalid_file_error(
            self, tmp_path: Path) -> None:
        config_path = tmp_path / "invalid.yaml"
        config_path.write_text("mode: per_layer_dynamic\n")

        with pytest.raises(
                ValidationError,
                match=r"Failed to load MoE load balancer config file:"):
            MoeConfig(load_balancer=str(config_path))


@pytest.mark.cpu_only
class TestDecodingBaseConfigMoeTactic:
    """``speculative_config.moe_tactic`` is checked as ``moe_config.tactic`` is."""

    def test_is_stored_stripped_and_in_lowercase(self) -> None:
        config = MTPDecodingConfig(max_draft_len=1,
                                   moe_tactic=" CUTLASS.Grouped_GEMM ")

        assert config.moe_tactic == "cutlass.grouped_gemm"

    @pytest.mark.parametrize(
        "moe_tactic, message",
        [("cutlass.", "malformed segment"), ("a.b.c.d.e", "5 segments")],
        ids=["trailing_dot", "five_segments"],
    )
    def test_rejects_malformed_ids_at_construction(self, moe_tactic: str,
                                                   message: str) -> None:
        with pytest.raises(ValidationError,
                           match=f"speculative_config.moe_tactic.*{message}"):
            DecodingBaseConfig(moe_tactic=moe_tactic)

    @pytest.mark.parametrize(
        "moe_tactic, message",
        [
            ("cutlas", "unknown MoE impl token 'cutlas' in 'cutlas'. "
             "Closest known values: ['cutlass'"),
            ("*", "constrains no field"),
            ("cutlass.mega_moe", "matches no registered implementation"),
        ],
        ids=["unknown_segment", "wildcards_only", "no_match"],
    )
    def test_rejects_ids_naming_no_implementation(self, moe_tactic: str,
                                                  message: str) -> None:
        with pytest.raises(
                ValidationError,
                match=f"speculative_config.moe_tactic.*{re.escape(message)}"):
            DecodingBaseConfig(moe_tactic=moe_tactic)

    @pytest.mark.parametrize("moe_backend", [None, "AUTO"])
    def test_accepts_a_backend_that_names_no_implementation(
            self, moe_backend: str | None) -> None:
        config = DecodingBaseConfig(moe_backend=moe_backend,
                                    moe_tactic="cutlass")

        assert config.moe_tactic == "cutlass"

    def test_rejects_a_concrete_backend_next_to_it(self) -> None:
        with pytest.raises(ValidationError, match="both choose"):
            DecodingBaseConfig(moe_backend="CUTLASS", moe_tactic="cutlass")

    def test_yaml_round_trip(self) -> None:
        restored = TypeAdapter(SpeculativeConfig).validate_python(
            yaml.safe_load("""
decoding_type: MTP
max_draft_len: 1
moe_tactic: cutlass.nvfp4
"""))

        assert isinstance(restored, MTPDecodingConfig)
        assert restored.moe_tactic == "cutlass.nvfp4"
        assert restored.model_dump()["moe_tactic"] == "cutlass.nvfp4"


@pytest.mark.cpu_only
class TestMoeConfigTactic:
    """``MoeConfig.tactic`` is checked by MoE resolution's request parsing when built.

    ``test_moe_impl_identity.py`` covers what is checked only at resolution.
    """

    @pytest.mark.parametrize(
        "tactic",
        [
            "trtllm.cutlass.grouped_gemm.nvfp4",
            "trtllm.trtllm_gen",
            "cutlass",
            "grouped_gemm.nvfp4",
            "*.cutlass.*.nvfp4",
        ],
        ids=["full", "truncated", "one_segment", "partial", "wildcards"],
    )
    def test_accepts_well_formed_ids(self, tactic: str) -> None:
        assert MoeConfig(tactic=tactic).tactic == tactic

    @pytest.mark.parametrize("tactic", ["CUTLASS", " Cutlass "])
    def test_is_stored_stripped_and_in_lowercase(self, tactic: str) -> None:
        assert MoeConfig(tactic=tactic).tactic == "cutlass"

    @pytest.mark.parametrize(
        "tactic, message",
        [
            ("", "malformed segment"),
            ("cutlass.", "malformed segment"),
            ("cutlass..nvfp4", "malformed segment"),
            ("cut-lass", "malformed segment"),
            ("cut lass", "malformed segment"),
            ("_cutlass", "malformed segment"),
            ("cut__lass", "malformed segment"),
            ("cutlass\n.nvfp4", "malformed segment"),
            ("a.b.c.d.e", "5 segments"),
        ],
        ids=[
            "empty", "trailing_dot", "empty_segment", "hyphen", "space",
            "leading_underscore", "double_underscore", "embedded_newline",
            "five_segments"
        ],
    )
    def test_rejects_malformed_ids_at_construction(self, tactic: str,
                                                   message: str) -> None:
        with pytest.raises(ValidationError, match=message):
            MoeConfig(tactic=tactic)

    @pytest.mark.parametrize(
        "tactic, message",
        [
            ("cutlas", "unknown MoE impl token 'cutlas' in 'cutlas'. "
             "Closest known values: ['cutlass'"),
            ("Auto", "unknown MoE impl token 'auto'"),
            ("nosuchprovider.nvfp4", "unknown MoE impl token 'nosuchprovider'"),
            ("*", "constrains no field"),
            ("*.*.*.*", "constrains no field"),
            ("cutlass.mega_moe", "'*.cutlass.mega_moe.*' matches no registered "
             "implementation"),
            ("nvfp4.fp8", "sets field 'quant' twice"),
        ],
        ids=[
            "typo", "auto", "unknown_provider", "wildcard", "wildcards",
            "no_match", "field_twice"
        ],
    )
    def test_rejects_ids_naming_no_implementation(self, tactic: str,
                                                  message: str) -> None:
        with pytest.raises(ValidationError,
                           match=f"moe_config.tactic.*{re.escape(message)}"):
            MoeConfig(tactic=tactic)

    def test_rejects_a_concrete_backend_next_to_a_tactic(self) -> None:
        with pytest.raises(ValidationError, match="both choose"):
            MoeConfig(backend="CUTLASS", tactic="cutlass")

    def test_accepts_an_explicit_auto_backend_next_to_a_tactic(self) -> None:
        config = MoeConfig(backend="AUTO", tactic="cutlass")

        assert config.backend == "AUTO"
        assert config.tactic == "cutlass"

    @pytest.mark.parametrize("tactic",
                             ["trtllm.cutedsl.mega_moe.nvfp4", "mega_moe"])
    def test_per_layer_dynamic_eplb_leaves_backend_to_the_tactic(
            self, tactic: str) -> None:
        """Resolution picks the match that consumes per-layer dynamic plans."""
        config = MoeConfig(tactic=tactic,
                           load_balancer={
                               "mode": "per_layer_dynamic",
                               "num_slots": 72
                           })

        assert config.backend == "AUTO"
        assert config.tactic == tactic
        assert isinstance(config.load_balancer,
                          MoePerLayerDynamicLoadBalancerConfig)

    @pytest.mark.parametrize("tactic", ["cutlass", "deepgemm.mega_moe"])
    def test_per_layer_dynamic_eplb_rejects_tactics_that_cannot_consume_it(
            self, tactic: str) -> None:
        with pytest.raises(ValidationError,
                           match="per-layer dynamic EPLB requires a "
                           "moe_config.tactic"):
            MoeConfig(tactic=tactic,
                      load_balancer={
                          "mode": "per_layer_dynamic",
                          "num_slots": 72
                      })

    def test_survives_a_rebuild_from_its_own_dump(self) -> None:
        """A full dump marks ``backend`` as set; the rebuild must still pass."""
        config = MoeConfig(tactic="Cutlass", max_num_tokens=64)

        rebuilt = MoeConfig(**config.model_dump())

        assert rebuilt == config
        assert "backend" in rebuilt.model_fields_set

    def test_reaches_the_model_config(self) -> None:
        """The loader hands ``tactic`` to the checkpoint loader as ``moe_tactic``."""

        class _StopAfterLoadConfig(Exception):
            pass

        args = TorchLlmArgs(model="/tmp/dummy_model",
                            moe_config=MoeConfig(tactic="Grouped_GEMM.NVFP4"))
        checkpoint_loader = create_autospec(HfCheckpointLoader,
                                            instance=True,
                                            spec_set=True)
        checkpoint_loader.load_config.side_effect = _StopAfterLoadConfig
        loader = model_loader_mod.ModelLoader(
            args,
            args.parallel_config.to_mapping(),
            spec_config=None,
            sparse_attention_config=None,
            max_num_tokens=args.max_num_tokens,
            max_seq_len=args.max_seq_len,
        )

        with pytest.raises(_StopAfterLoadConfig):
            loader._load_and_validate_config("/tmp/dummy_model",
                                             checkpoint_loader)

        kwargs = checkpoint_loader.load_config.call_args.kwargs
        assert kwargs["moe_tactic"] == "grouped_gemm.nvfp4"
        assert kwargs["moe_backend"] == "AUTO"


@pytest.mark.cpu_only
class TestMoeConfigAdaptiveEplb:

    def test_adaptive_mode_parses_to_its_config(self) -> None:
        config = MoeConfig(backend="MEGAMOE_CUTEDSL",
                           load_balancer={
                               "mode": "adaptive",
                               "num_slots": 512
                           })
        assert isinstance(config.load_balancer, MoeAdaptiveLoadBalancerConfig)
        assert config.load_balancer.num_slots == 512

    @pytest.mark.parametrize("backend", ["AUTO", "MEGAMOE_CUTEDSL"])
    def test_auto_resolves_to_the_backend_that_balances(self,
                                                        backend: str) -> None:
        """AUTO becomes MEGAMOE_CUTEDSL, as under per-layer dynamic EPLB.

        The architecture's AUTO choice (TRTLLM-Gen for DeepSeek-V4 on SM100,
        CUTLASS otherwise) has no implementation that supports adaptive EPLB,
        so keeping AUTO would leave the balancer without a layer. A layer
        MegaMoE CuteDSL cannot serve still runs as plain EP.
        """
        config = MoeConfig(backend=backend,
                           load_balancer={
                               "mode": "adaptive",
                               "num_slots": 512
                           })
        assert config.backend == "MEGAMOE_CUTEDSL"

    def test_a_tactic_keeps_auto(self) -> None:
        config = MoeConfig(tactic="cutedsl.mega_moe",
                           load_balancer={
                               "mode": "adaptive",
                               "num_slots": 512
                           })
        assert config.backend == "AUTO"

    @pytest.mark.parametrize("backend",
                             ["CUTLASS", "TRTLLM", "MEGAMOE_DEEPGEMM"])
    def test_refuses_a_backend_that_cannot_balance(self, backend: str) -> None:
        """The error says which backend balances, why, and what to set.

        Before, every layer ran outside the balancer and it only logged.
        """
        with pytest.raises(ValidationError) as error:
            MoeConfig(backend=backend,
                      load_balancer={
                          "mode": "adaptive",
                          "num_slots": 512
                      })
        text = str(error.value)
        assert f"moe_config.backend='{backend}' cannot run adaptive EPLB" in text
        assert "runs only on the MEGAMOE_CUTEDSL MoE backend" in text
        assert "Set moe_config.backend to 'MEGAMOE_CUTEDSL' or 'AUTO'" in text

    def test_unquoted_yaml_off_switches(self) -> None:
        """``yaml.safe_load`` reads unquoted ``off`` as False; the switches take it."""
        config = MoeConfig(**yaml.safe_load("backend: MEGAMOE_CUTEDSL\n"
                                            "load_balancer:\n"
                                            "  mode: adaptive\n"
                                            "  num_slots: 512\n"
                                            "  balance: off\n"
                                            "  time_model: off\n"))
        assert isinstance(config.load_balancer, MoeAdaptiveLoadBalancerConfig)
        assert config.load_balancer.balance == "off"
        assert config.load_balancer.time_model == "off"
        on = MoeAdaptiveLoadBalancerConfig(num_slots=512, balance=True)
        assert on.balance == "on"
        with pytest.raises(ValidationError):
            MoeAdaptiveLoadBalancerConfig(num_slots=512, time_model=True)

    def test_tactic_must_match_an_implementation_that_balances(self) -> None:
        adaptive = {"mode": "adaptive", "num_slots": 512}
        MoeConfig(tactic="cutedsl.mega_moe", load_balancer=adaptive)
        with pytest.raises(ValidationError,
                           match="none of which supports adaptive EPLB"):
            MoeConfig(tactic="cutlass", load_balancer=adaptive)

    @pytest.mark.parametrize(
        "num_slots, num_experts, message",
        [
            pytest.param(12, 6, "multiple of `ep_size`", id="experts-ep"),
            pytest.param(8, 12, "at least `num_experts`", id="few-slots"),
            pytest.param(10, 8, "divisible by `ep_size`", id="slots-ep"),
            pytest.param(8, 8, "at least 16", id="no-spare-slot"),
            pytest.param(12, 8, "at least 16", id="one-spare-slot"),
        ],
    )
    def test_validates_expert_capacity_after_setup(self, num_slots: int,
                                                   num_experts: int,
                                                   message: str) -> None:
        config = MoeAdaptiveLoadBalancerConfig(num_slots=num_slots)
        with pytest.raises(ValueError, match=message):
            config.setup(ep_rank=0, ep_size=4)
            config.validate_expert_capacity(num_experts)

    def test_expert_capacity_requires_setup(self) -> None:
        config = MoeAdaptiveLoadBalancerConfig(num_slots=16)
        with pytest.raises(ValueError, match=r"Call setup\(\)"):
            config.validate_expert_capacity(num_experts=8)
        with pytest.raises(ValueError, match=r"Call setup\(\)"):
            config.least_slots(8)
        config.setup(ep_rank=0, ep_size=4)
        config.validate_expert_capacity(num_experts=8)

    def test_balance_off_takes_the_home_slots_alone(self) -> None:
        """``balance: off`` installs no replica, so it needs no spare slot."""
        config = MoeAdaptiveLoadBalancerConfig(num_slots=8, balance="off")
        config.setup(ep_rank=0, ep_size=4)
        config.validate_expert_capacity(num_experts=8)
        with pytest.raises(ValueError, match="at least `num_experts`"):
            config.validate_expert_capacity(num_experts=12)

    @pytest.mark.parametrize(
        "ep_size, least",
        [(32, 448), (64, 512), (128, 640), (96, 576)],
    )
    def test_least_slots_leave_every_rank_a_free_slot(self, ep_size: int,
                                                      least: int) -> None:
        """The least slot count gives every rank two spare slots.

        384 experts: one spare slot per rank (512 slots at EP128) leaves a planned layout no free
        slot to install into.
        """
        from tensorrt_llm._torch.moe.fused_moe.adaptive_eplb.policy import (
            ExpertGeometry, active_slots)
        config = MoeAdaptiveLoadBalancerConfig(num_slots=least)
        config.setup(ep_rank=0, ep_size=ep_size)
        assert config.least_slots(384) == least
        config.validate_expert_capacity(384)
        geometry = ExpertGeometry(384, least, ep_size)
        assert active_slots(geometry) == least - ep_size
        with pytest.raises(ValueError, match=f"at least {least}"):
            short = MoeAdaptiveLoadBalancerConfig(num_slots=least - ep_size)
            short.setup(ep_rank=0, ep_size=ep_size)
            short.validate_expert_capacity(384)

    def test_experts_not_divisible_by_ep_are_refused(self) -> None:
        ep_size = 72  # 384 experts do not divide over 72 ranks; any other non-divisor hits the same check
        config = MoeAdaptiveLoadBalancerConfig(num_slots=ep_size * 8)
        config.setup(ep_rank=0, ep_size=ep_size)
        with pytest.raises(ValueError, match="multiple of `ep_size`"):
            config.validate_expert_capacity(384)


@pytest.mark.cpu_only
def test_rejection_sampling_allows_attention_dp(monkeypatch):
    """ADP (incl. ADP+LM-head-TP) supports rejection sampling.

    The draft path bypasses LM-head-TP for advanced sampling and the greedy
    flag is group-synchronized, so the former attention-DP gate is lifted.
    """
    import tensorrt_llm._torch.flashinfer_utils as fi_utils
    monkeypatch.setattr(fi_utils, "IS_FLASHINFER_AVAILABLE", True)

    # Vanilla MTP is one of the "newly wired" methods the parallel gate used
    # to cover: lifting the ADP gate is the actual behavior change here.
    for lm_head_tp in (False, True):
        spec_cfg = MTPDecodingConfig(max_draft_len=2,
                                     use_rejection_sampling=True,
                                     use_mtp_vanilla=True)
        args = TorchLlmArgs(model=llama_model_path,
                            enable_attention_dp=True,
                            enable_lm_head_tp_in_adp=lm_head_tp,
                            speculative_config=spec_cfg)
        assert args.speculative_config.use_rejection_sampling is True

    # MTP-Eagle (default) was never parallel-gated; keep it as a regression
    # guard that the gate rework did not accidentally start rejecting it.
    spec_cfg = MTPDecodingConfig(max_draft_len=2, use_rejection_sampling=True)
    args = TorchLlmArgs(model=llama_model_path,
                        enable_attention_dp=True,
                        enable_lm_head_tp_in_adp=True,
                        speculative_config=spec_cfg)
    assert args.speculative_config.use_rejection_sampling is True


@pytest.mark.cpu_only
def test_rejection_sampling_still_gated_on_context_parallel():
    """Context parallelism remains an unsupported rejection combination.

    Explicit opt-in raises; default-inherited silently disables. The parallel
    gate applies to the newly wired methods (vanilla MTP, PARD, DFlash,
    DraftTarget one-model), so use vanilla MTP here.
    """
    spec_cfg = MTPDecodingConfig(max_draft_len=2,
                                 use_rejection_sampling=True,
                                 use_mtp_vanilla=True)
    with pytest.raises(ValueError, match="context parallelism"):
        TorchLlmArgs(model=llama_model_path,
                     context_parallel_size=2,
                     cp_config=CpConfig(cp_type="HELIX"),
                     speculative_config=spec_cfg)


@pytest.mark.cpu_only
@pytest.mark.parametrize("config_cls", [
    "MTPDecodingConfig", "PARDDecodingConfig", "DFlashDecodingConfig",
    "DSparkDecodingConfig"
])
def test_rejection_sampling_guided_decoding_gate(monkeypatch, config_cls):
    """Guided decoding with rejection sampling is allowed for DSpark only.

    Its verification runs against the grammar-masked target and its workers roll the matcher back.
    DSpark shares is_parallel_draft() with PARD and DFlash, which stay gated like MTP.
    """
    import tensorrt_llm._torch.flashinfer_utils as fi_utils
    from tensorrt_llm.llmapi import llm_args
    monkeypatch.setattr(fi_utils, "IS_FLASHINFER_AVAILABLE", True)

    if config_cls == "MTPDecodingConfig":
        spec_cfg = MTPDecodingConfig(max_draft_len=2,
                                     use_rejection_sampling=True,
                                     use_mtp_vanilla=True)
    else:  # the drafter is embedded in the target, so no checkpoint is needed
        spec_cfg = getattr(llm_args,
                           config_cls)(max_draft_len=3,
                                       speculative_model=llama_model_path,
                                       use_rejection_sampling=True)
    kwargs = dict(model=llama_model_path,
                  guided_decoding_backend="xgrammar",
                  speculative_config=spec_cfg)
    if config_cls == "DSparkDecodingConfig":
        assert TorchLlmArgs(**kwargs).speculative_config.use_rejection_sampling
    else:
        with pytest.raises(ValueError, match="guided decoding is enabled"):
            TorchLlmArgs(**kwargs)


def _dspark():
    from tensorrt_llm.llmapi.llm_args import DSparkDecodingConfig
    return DSparkDecodingConfig(max_draft_len=3,
                                speculative_model=llama_model_path,
                                use_rejection_sampling=True)


@pytest.mark.cpu_only
@pytest.mark.parametrize("kwargs, missing", [
    ({}, "guided_decoding_backend"),
    ({
        "guided_decoding_backend": "xgrammar",
        "tensor_parallel_size": 2
    }, "DSpark"),
    ({
        "guided_decoding_backend": "xgrammar",
        "speculative_config": "dspark"
    }, "tensor_parallel_size > 1"),
    ({
        "guided_decoding_backend": "xgrammar",
        "speculative_config": "dspark",
        "tensor_parallel_size": 2,
        "enable_attention_dp": True
    }, "enable_attention_dp"),
    ({
        "guided_decoding_backend": "xgrammar",
        "speculative_config": "dspark",
        "tensor_parallel_size": 2,
        "pipeline_parallel_size": 2
    }, "pipeline_parallel_size"),
])
def test_guided_decoding_rank_split_is_validated(kwargs, missing):
    """The rank split is off by default and rejects setups that cannot split the build."""
    assert TorchLlmArgs(
        model=llama_model_path).guided_decoding_rank_split is False
    if kwargs.get("speculative_config") == "dspark":
        kwargs = {**kwargs, "speculative_config": _dspark()}
    with pytest.raises(ValueError, match=missing):
        TorchLlmArgs(model=llama_model_path,
                     guided_decoding_rank_split=True,
                     **kwargs)
    args = TorchLlmArgs(model=llama_model_path,
                        guided_decoding_backend="xgrammar",
                        speculative_config=_dspark(),
                        tensor_parallel_size=2,
                        guided_decoding_rank_split=True)
    assert args.guided_decoding_rank_split is True


@pytest.mark.cpu_only
@pytest.mark.parametrize("cp_config", [None, CpConfig(cp_type="RING")],
                         ids=["no_cp_config", "ring"])
def test_context_parallelism_rejects_unsupported_cp_config(cp_config):
    with pytest.raises(ValueError,
                       match="requires cp_config.cp_type HELIX or ULYSSES"):
        TorchLlmArgs(model="/tmp/dummy_model",
                     context_parallel_size=2,
                     cp_config=cp_config)


@pytest.mark.cpu_only
@pytest.mark.parametrize("context_parallel_size,cp_config",
                         [(1, CpConfig()), (1, CpConfig(cp_type="RING")),
                          (1, None), (2, CpConfig(cp_type="HELIX")),
                          (2, CpConfig(cp_type="ULYSSES")), (2, CpConfig())],
                         ids=[
                             "one_rank_default", "one_rank_ring",
                             "one_rank_no_cp_config", "helix", "ulysses",
                             "default_ulysses"
                         ])
def test_context_parallelism_accepts_supported_cp_config(
        context_parallel_size, cp_config):
    args = TorchLlmArgs(model="/tmp/dummy_model",
                        context_parallel_size=context_parallel_size,
                        cp_config=cp_config)
    assert args.context_parallel_size == context_parallel_size
    assert args.cp_config == cp_config


@pytest.mark.cpu_only
@pytest.mark.parametrize("cp_config",
                         [CpConfig(), CpConfig(cp_type="RING")],
                         ids=["default", "ring"])
def test_single_cp_rank_mapping_carries_no_cp_config(cp_config):
    args = TorchLlmArgs(model="/tmp/dummy_model",
                        context_parallel_size=1,
                        cp_config=cp_config)
    mapping = args.parallel_config.to_mapping()
    assert mapping.cp_size == 1
    assert mapping.cp_config == {}
    assert args._kv_cache_estimation_runs()


@pytest.mark.cpu_only
@pytest.mark.parametrize("backend,skip_estimation,expected", [
    ("TRTLLM", "0", True),
    ("TRTLLM", "1", False),
    ("VANILLA", "0", False),
])
def test_ulysses_cache_estimation_policy(monkeypatch, backend, skip_estimation,
                                         expected):
    monkeypatch.setenv("TRTLLM_SKIP_KV_CACHE_ESTIMATION", skip_estimation)
    args = TorchLlmArgs(model="/tmp/dummy_model",
                        context_parallel_size=2,
                        cp_config=CpConfig(cp_type="ULYSSES"),
                        attn_backend=backend)
    assert args.parallel_config.to_mapping().attn_tp_size == 2
    assert args._kv_cache_estimation_runs() is expected


@pytest.mark.cpu_only
def test_context_parallelism_mapping_keeps_cp_config():
    args = TorchLlmArgs(model="/tmp/dummy_model",
                        context_parallel_size=2,
                        cp_config=CpConfig(cp_type="HELIX",
                                           tokens_per_block=32),
                        kv_cache_config=KvCacheConfig(tokens_per_block=32))
    mapping = args.parallel_config.to_mapping()
    assert mapping.cp_config == {
        "cp_type": CpType.HELIX,
        "tokens_per_block": 32
    }
    # Aggregated Helix (no cache transceiver) profiles a forward to size KV.
    assert args._kv_cache_estimation_runs()


@pytest.mark.cpu_only
@pytest.mark.parametrize("backend",
                         ["DEFAULT", "UCX", "NIXL", "MOONCAKE", "MPI"])
@pytest.mark.parametrize("dict_config", [False, True])
def test_dflash_disagg_warns_about_degraded_acceptance(
        tmp_path: Path, backend: str, dict_config: bool) -> None:
    speculative_config = DFlashDecodingConfig(max_draft_len=2,
                                              use_rejection_sampling=False)
    cache_transceiver_config = CacheTransceiverConfig(backend=backend)
    if dict_config:
        speculative_config = speculative_config.model_dump()
        cache_transceiver_config = cache_transceiver_config.model_dump()

    with (patch.object(llm_args_mod.logger, "warning")) as warning:
        args = TorchLlmArgs(model=tmp_path,
                            gpus_per_node=1,
                            speculative_config=speculative_config,
                            cache_transceiver_config=cache_transceiver_config)

    # Accepted, not rejected: the configuration runs, only acceptance suffers.
    assert isinstance(args.speculative_config, DFlashDecodingConfig)
    assert args.cache_transceiver_config.backend == backend
    assert any("DFlash acceptance is degraded" in call.args[0]
               for call in warning.call_args_list)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "cache_transceiver_config",
    [None, {}, CacheTransceiverConfig(backend=None)])
def test_dflash_aggregated_config_allowed(
        tmp_path: Path,
        cache_transceiver_config: CacheTransceiverConfig | dict | None) -> None:
    with (patch.object(llm_args_mod.logger, "warning")) as warning:
        args = TorchLlmArgs(model=tmp_path,
                            gpus_per_node=1,
                            speculative_config=DFlashDecodingConfig(
                                max_draft_len=2, use_rejection_sampling=False),
                            cache_transceiver_config=cache_transceiver_config)
    assert isinstance(args.speculative_config, DFlashDecodingConfig)
    assert (args.cache_transceiver_config is None
            or args.cache_transceiver_config.backend is None)
    assert not any("DFlash acceptance is degraded" in call.args[0]
                   for call in warning.call_args_list)


@pytest.mark.cpu_only
@pytest.mark.parametrize("speculative_config",
                         [None, NGramDecodingConfig(max_draft_len=2)])
def test_disagg_config_without_dflash_allowed(
        tmp_path: Path, speculative_config: NGramDecodingConfig | None) -> None:
    with (patch.object(llm_args_mod.logger, "warning")) as warning:
        args = TorchLlmArgs(
            model=tmp_path,
            gpus_per_node=1,
            speculative_config=speculative_config,
            cache_transceiver_config=CacheTransceiverConfig(backend="NIXL"))
    assert args.speculative_config == speculative_config
    assert args.cache_transceiver_config.backend == "NIXL"
    assert not any("DFlash acceptance is degraded" in call.args[0]
                   for call in warning.call_args_list)


@pytest.mark.cpu_only
class TestYaml:

    def _yaml_to_dict(self, yaml_content: str) -> dict:
        with tempfile.NamedTemporaryFile(delete=False) as f:
            f.write(yaml_content.encode('utf-8'))
            f.flush()
            f.seek(0)
            dict_content = yaml.safe_load(f)
        return dict_content

    def test_llm_args_with_kvcache_config(self):
        yaml_content = """
kv_cache_config:
    enable_block_reuse: True
    max_tokens: 1024
    max_attention_window: [1024, 1024, 1024]
    """
        llm_args_dict = self._yaml_to_dict(yaml_content)

        llm_args = TorchLlmArgs(model=llama_model_path, **llm_args_dict)
        assert llm_args.kv_cache_config.enable_block_reuse == True
        assert llm_args.kv_cache_config.max_tokens == 1024
        assert llm_args.kv_cache_config.max_attention_window == [
            1024, 1024, 1024
        ]

    def test_from_yaml_migrates_legacy_mamba_interval(self, tmp_path):
        yaml_path = tmp_path / "legacy_mamba_interval.yaml"
        yaml_path.write_text(
            yaml.safe_dump({
                "model": str(llama_model_path),
                "kv_cache_config": {
                    "mamba_state_cache_interval": 64,
                },
            }),
            encoding="utf-8",
        )

        llm_args = TorchLlmArgs.from_yaml(yaml_path)

        assert llm_args.kv_cache_config.mamba_state_config.periodic_snapshot_interval == 64

    def test_from_yaml_enable_locality_domains(self, tmp_path):
        assert TorchLlmArgs(
            model=llama_model_path).enable_locality_domains is False

        yaml_path = tmp_path / "locality_domains.yaml"
        yaml_path.write_text(
            yaml.safe_dump({
                "model": str(llama_model_path),
                "enable_locality_domains": True,
            }),
            encoding="utf-8",
        )

        llm_args = TorchLlmArgs.from_yaml(yaml_path)

        assert llm_args.enable_locality_domains is True

    def test_from_yaml_empty_file_reports_missing_model(self, tmp_path):
        yaml_path = tmp_path / "empty.yaml"
        yaml_path.write_text("", encoding="utf-8")

        with pytest.raises(ValidationError, match="model"):
            TorchLlmArgs.from_yaml(yaml_path)

    def test_from_yaml_rejects_non_mapping_root(self, tmp_path):
        yaml_path = tmp_path / "list.yaml"
        yaml_path.write_text("[]", encoding="utf-8")

        with pytest.raises(ValueError,
                           match="Configuration file root must be a mapping"):
            TorchLlmArgs.from_yaml(yaml_path)

    def test_llm_args_with_pydantic_options(self):
        yaml_content = """
max_batch_size: 16
max_num_tokens: 256
max_seq_len: 128
    """
        llm_args_dict = self._yaml_to_dict(yaml_content)

        llm_args = TorchLlmArgs(model=llama_model_path, **llm_args_dict)
        assert llm_args.max_batch_size == 16
        assert llm_args.max_num_tokens == 256
        assert llm_args.max_seq_len == 128

    @pytest.mark.parametrize("llm_args_cls", [TorchLlmArgs])
    def test_llm_args_with_model_kwargs(self, llm_args_cls):
        yaml_content = """
model_kwargs:
    num_hidden_layers: 2
    """
        llm_args_dict = self._yaml_to_dict(yaml_content)
        llm_args = llm_args_cls(model=llama_model_path, **llm_args_dict)
        assert llm_args.model_kwargs['num_hidden_layers'] == 2


@pytest.mark.cpu_only
@pytest.mark.parametrize("llm_args_cls", [TorchLlmArgs])
class TestEncoderRuntimeSizes:
    """Cover encoder runtime size fields.

    `encoder_max_num_tokens` is the user-facing multimodal encoder scheduling
    and AttentionMetadata budget. It is PyTorch-backend only, so it lives on
    `TorchLlmArgs` rather than the shared `BaseLlmArgs`.
    """

    def test_defaults_are_none(self, llm_args_cls):
        llm_args = llm_args_cls(model=llama_model_path)
        assert llm_args.encoder_max_batch_size is None
        assert llm_args.encoder_max_num_tokens is None

    @pytest.mark.parametrize(
        "field_name, invalid_value",
        [
            ("encoder_max_batch_size", 0),
            ("encoder_max_batch_size", -1),
            ("encoder_max_num_tokens", 0),
            ("encoder_max_num_tokens", -1),
        ],
    )
    def test_rejects_non_positive(self, llm_args_cls, field_name,
                                  invalid_value):
        with pytest.raises(ValidationError):
            llm_args_cls(model=llama_model_path, **{field_name: invalid_value})


class TestEagerEncoderSchedulingCompatibility:
    """Args parsing defers capability-dependent EAGER checks until model load."""

    def test_eager_feature_combinations_are_deferred_until_model_load(self):
        args = TorchLlmArgs(
            model=llama_model_path,
            enable_attention_dp=True,
            cache_transceiver_config=CacheTransceiverConfig(backend="NIXL"),
            multimodal_config=MultimodalConfig(
                encoder_scheduling_policy="EAGER"))
        assert args.multimodal_config.encoder_scheduling_policy == "EAGER"


@pytest.mark.cpu_only
def test_decoding_type_eagle3_parses_to_eagle3_decoding_config():
    adapter = TypeAdapter(SpeculativeConfig)
    spec_cfg = adapter.validate_python(
        dict(decoding_type="Eagle3",
             max_draft_len=3,
             speculative_model="/path/to/draft/model"))
    assert isinstance(spec_cfg, Eagle3DecodingConfig)


@pytest.mark.cpu_only
def test_decoding_type_eagle_warns_on_pytorch_backend(monkeypatch):
    warnings_seen: list[str] = []

    def _capture_warning(msg, *args, **kwargs):
        warnings_seen.append(str(msg))

    monkeypatch.setattr(llm_args_mod.logger, "warning", _capture_warning)

    spec_cfg = EagleDecodingConfig(decoding_type="Eagle",
                                   max_draft_len=3,
                                   speculative_model="/path/to/draft/model")

    TorchLlmArgs(model=llama_model_path, speculative_config=spec_cfg)

    assert any(
        "EAGLE (v1/v2) draft checkpoints are incompatible with Eagle3" in m
        for m in warnings_seen)


@pytest.mark.cpu_only
def test_dspark_block_size_resolved_from_checkpoint(tmp_path):
    (tmp_path / "config.json").write_text('{"dspark_block_size": 5}')
    spec_cfg = DSparkDecodingConfig(max_draft_len=5,
                                    speculative_model=str(tmp_path))

    args = TorchLlmArgs(
        model="/tmp/dummy_model",
        skip_tokenizer_init=True,
        speculative_config=spec_cfg,
    )

    assert isinstance(args.speculative_config, DSparkDecodingConfig)
    assert args.speculative_config.block_size == 5


@pytest.mark.cpu_only
def test_dspark_block_size_must_match_max_draft_len(tmp_path):
    (tmp_path / "config.json").write_text('{"dspark_block_size": 4}')
    spec_cfg = DSparkDecodingConfig(max_draft_len=5,
                                    speculative_model=str(tmp_path))

    with pytest.raises(ValueError, match="block_size must equal max_draft_len"):
        TorchLlmArgs(
            model="/tmp/dummy_model",
            skip_tokenizer_init=True,
            speculative_config=spec_cfg,
        )


@pytest.mark.cpu_only
@pytest.mark.parametrize("draft_config, expected_variant", [
    ({
        "architectures": ["DFlashDraftModel"]
    }, 1),
    ({
        "architectures": ["DFlash2DraftModel"]
    }, 2),
    ({
        "dflash_config": {
            "conv_kernel_size": 2
        }
    }, 2),
    ({
        "dflash_config": {
            "selector_rank": 4
        }
    }, 2),
    ({
        "architectures": ["LiLiCorrDraftModel"],
        "dflash_config": {
            "selector_rank": 4
        }
    }, 1),
],
                         ids=[
                             "dflash", "dflash2_label", "dflash2_conv",
                             "dflash2_selector", "lilicorr"
                         ])
def test_dflash_spec_dec_variant_resolved_from_checkpoint(
        tmp_path, draft_config, expected_variant):
    (tmp_path / "config.json").write_text(json.dumps(draft_config))
    spec_cfg = DFlashDecodingConfig(max_draft_len=3,
                                    speculative_model=str(tmp_path))

    spec_cfg.resolve_from_checkpoint()

    assert spec_cfg.spec_dec_variant == expected_variant


@pytest.mark.cpu_only
def test_dflash_spec_dec_variant_unknown_until_checkpoint_read():
    # A HF repo id has no readable config.json until it is downloaded, so the
    # version must not be reported as DFlash 1 before then.
    spec_cfg = DFlashDecodingConfig(max_draft_len=3,
                                    speculative_model="org/dflash-drafter")

    spec_cfg.resolve_from_checkpoint()

    assert spec_cfg.spec_dec_variant is None


@pytest.mark.cpu_only
def test_dspark_context_kv_only_requires_standalone_checkpoint(tmp_path):
    (tmp_path / "config.json").write_text('{"model_type": "deepseek_v41"}')
    spec_cfg = DSparkDecodingConfig(max_draft_len=3,
                                    speculative_model=tmp_path,
                                    context_kv_only=True)
    with pytest.raises(ValueError,
                       match="context_kv_only requires a standalone DSpark"):
        spec_cfg.resolve_from_checkpoint()


class _InstanceHooksTarget:

    @property
    def runtime_hooks(self) -> RuntimeHooks:
        return RuntimeHooks(dflash_policy=DFlashRuntimePolicy(
            supports_context_kv_only=True,
            supports_helix_rejection_sampling=True))


@pytest.mark.cpu_only
def test_dspark_context_projection_requires_target_and_server_support(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:

    class SupportedTarget:
        runtime_hooks = RuntimeHooks(dflash_policy=DFlashRuntimePolicy(
            supports_context_kv_only=True))

    class UnsupportedTarget:
        pass

    (tmp_path / "config.json").write_text('{"dspark_block_size": 3}')
    spec = DSparkDecodingConfig(max_draft_len=3, speculative_model=tmp_path)
    args = TorchLlmArgs(model="/tmp/dummy_model",
                        skip_tokenizer_init=True,
                        speculative_config=spec)
    config = SimpleNamespace(spec_config=args.speculative_config,
                             modeling_v2_target=_InstanceHooksTarget)
    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "context")
    args._validate_dflash_target(config)
    config.spec_config.context_kv_only = True
    for target in (UnsupportedTarget, _InstanceHooksTarget):
        config.modeling_v2_target = target
        with pytest.raises(ValueError, match=f"{target.__name__}.*Unset"):
            args._validate_dflash_target(config)
    config.modeling_v2_target = SupportedTarget
    args._validate_dflash_target(config)
    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "generation")
    with pytest.raises(ValueError, match="requires a disaggregated context"):
        args._validate_dflash_target(config)


@pytest.mark.cpu_only
@pytest.mark.parametrize("explicit", [False, True],
                         ids=["inherited", "explicit"])
def test_dspark_helix_uses_implicit_embedded_checkpoint(tmp_path: Path,
                                                        explicit: bool) -> None:
    index = tmp_path / "model.safetensors.index.json"
    index.write_text('{"weight_map": {"mtp.0.weight": "model.safetensors"}}')
    spec = DSparkDecodingConfig(max_draft_len=3, use_rejection_sampling=True)
    if not explicit:
        spec.model_fields_set.discard("use_rejection_sampling")
    kwargs = dict(model=str(tmp_path),
                  skip_tokenizer_init=True,
                  context_parallel_size=2,
                  cp_config=CpConfig(cp_type="HELIX"),
                  speculative_config=spec)
    if explicit:
        with pytest.raises(ValueError, match="context parallelism is active"):
            TorchLlmArgs(**kwargs)
    else:
        args = TorchLlmArgs(**kwargs)
        resolved = args.speculative_config
        assert isinstance(resolved, DSparkDecodingConfig)
        assert resolved.speculative_model == args.model
        assert resolved.draft_is_embedded_in_target
        assert not resolved.use_rejection_sampling


@pytest.mark.cpu_only
@pytest.mark.parametrize("supported,explicit", [(True, True), (False, True),
                                                (False, False)])
def test_dspark_helix_sampling_follows_resolved_target(tmp_path: Path,
                                                       supported: bool,
                                                       explicit: bool) -> None:

    class SupportedTarget:
        runtime_hooks = RuntimeHooks(dflash_policy=DFlashRuntimePolicy(
            supports_helix_rejection_sampling=True))

    (tmp_path / "config.json").write_text('{"dspark_block_size": 3}')
    spec = DSparkDecodingConfig(max_draft_len=3,
                                speculative_model=tmp_path,
                                use_rejection_sampling=True)
    if not explicit:
        spec.model_fields_set.discard("use_rejection_sampling")
    args = TorchLlmArgs(model="/tmp/dummy_model",
                        skip_tokenizer_init=True,
                        context_parallel_size=2,
                        cp_config=CpConfig(cp_type="HELIX"),
                        speculative_config=spec)
    target = SupportedTarget if supported else _InstanceHooksTarget
    config = SimpleNamespace(spec_config=args.speculative_config,
                             modeling_v2_target=target)
    assert config.spec_config.use_rejection_sampling
    if explicit and not supported:
        with pytest.raises(ValueError, match="sampled DSpark"):
            args._validate_dflash_target(config)
    else:
        args._validate_dflash_target(config)
        assert config.spec_config.use_rejection_sampling is supported


@pytest.mark.cpu_only
def test_dspark_target_layer_ids_resolved_from_checkpoint(tmp_path):
    # When the user leaves target_layer_ids unset, the checkpoint's ordered
    # dspark_target_layer_ids must be adopted verbatim.
    (tmp_path / "config.json").write_text(
        '{"dspark_block_size": 5, "dspark_target_layer_ids": [3, 1, 2]}')
    spec_cfg = DSparkDecodingConfig(max_draft_len=5,
                                    speculative_model=str(tmp_path))

    args = TorchLlmArgs(
        model="/tmp/dummy_model",
        skip_tokenizer_init=True,
        speculative_config=spec_cfg,
    )

    # Order is preserved (projection columns are order-dependent).
    assert isinstance(args.speculative_config, DSparkDecodingConfig)
    assert args.speculative_config.target_layer_ids == [3, 1, 2]


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "spelling", ["prefixed", "plain", "dspark_config", "dflash_config"])
def test_dspark_nested_language_config(tmp_path: Path, spelling: str) -> None:
    values = {
        "target_layer_ids": [0, 20, 39],
        "mask_token_id": 0,
        "block_size": 5,
        "markov_rank": 256,
    }
    if spelling == "prefixed":
        config = {f"dspark_{key}": value for key, value in values.items()}
        config["dspark_noise_token_id"] = config.pop("dspark_mask_token_id")
    elif spelling == "plain":
        config = values
    else:
        config = {spelling: values}
    (tmp_path / "config.json").write_text(json.dumps({"text_config": config}),
                                          encoding="utf-8")

    args = TorchLlmArgs(
        model="/tmp/dummy_model",
        skip_tokenizer_init=True,
        speculative_config=DSparkDecodingConfig(max_draft_len=5,
                                                speculative_model=tmp_path),
    )
    spec = args.speculative_config
    assert isinstance(spec, DSparkDecodingConfig)
    assert spec.target_layer_ids == [0, 20, 39]
    assert spec.mask_token_id == 0
    assert spec.block_size == 5
    assert spec.markov_rank == 256


@pytest.mark.cpu_only
def test_dspark_language_scope_precedes_legacy_fallback(tmp_path: Path) -> None:
    config = {
        "dspark_target_layer_ids": [1, 2, 3],
        "dspark_markov_rank": 256,
        "text_config": {
            "dspark_target_layer_ids": [0, 20, 39],
            "dspark_noise_token_id": 0,
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")

    args = TorchLlmArgs(
        model="/tmp/dummy_model",
        skip_tokenizer_init=True,
        speculative_config=DSparkDecodingConfig(max_draft_len=5,
                                                speculative_model=tmp_path),
    )
    assert isinstance(args.speculative_config, DSparkDecodingConfig)
    assert args.speculative_config.target_layer_ids == [0, 20, 39]
    assert args.speculative_config.mask_token_id == 0
    assert args.speculative_config.markov_rank == 256


@pytest.mark.cpu_only
def test_dspark_target_layer_ids_matching_override_accepted(tmp_path):
    # An explicit override that matches the checkpoint list exactly is fine.
    (tmp_path / "config.json").write_text(
        '{"dspark_block_size": 5, "dspark_target_layer_ids": [1, 2, 3]}')
    spec_cfg = DSparkDecodingConfig(max_draft_len=5,
                                    speculative_model=str(tmp_path),
                                    target_layer_ids=[1, 2, 3])

    args = TorchLlmArgs(
        model="/tmp/dummy_model",
        skip_tokenizer_init=True,
        speculative_config=spec_cfg,
    )

    assert isinstance(args.speculative_config, DSparkDecodingConfig)
    assert args.speculative_config.target_layer_ids == [1, 2, 3]


@pytest.mark.cpu_only
def test_dspark_target_layer_ids_mismatched_count_rejected(tmp_path):
    # A different number of layers would mismatch main_proj.in_features.
    (tmp_path / "config.json").write_text(
        '{"dspark_block_size": 5, "dspark_target_layer_ids": [1, 2, 3]}')
    spec_cfg = DSparkDecodingConfig(max_draft_len=5,
                                    speculative_model=str(tmp_path),
                                    target_layer_ids=[1, 2])

    with pytest.raises(ValueError, match="must match the checkpoint"):
        TorchLlmArgs(
            model="/tmp/dummy_model",
            skip_tokenizer_init=True,
            speculative_config=spec_cfg,
        )


@pytest.mark.cpu_only
def test_dspark_target_layer_ids_same_count_different_layers_rejected(tmp_path):
    # Same count but different layers: shapes line up, but the draft would see
    # hidden states it was not trained on, so this must be rejected too.
    (tmp_path / "config.json").write_text(
        '{"dspark_block_size": 5, "dspark_target_layer_ids": [1, 2, 3]}')
    spec_cfg = DSparkDecodingConfig(max_draft_len=5,
                                    speculative_model=str(tmp_path),
                                    target_layer_ids=[1, 2, 4])

    with pytest.raises(ValueError, match="must match the checkpoint"):
        TorchLlmArgs(
            model="/tmp/dummy_model",
            skip_tokenizer_init=True,
            speculative_config=spec_cfg,
        )


@pytest.mark.cpu_only
def test_dspark_target_layer_ids_order_mismatch_rejected(tmp_path):
    # Same set but different order: projection columns are order-dependent, so a
    # reordered override must be rejected rather than silently accepted.
    (tmp_path / "config.json").write_text(
        '{"dspark_block_size": 5, "dspark_target_layer_ids": [1, 2, 3]}')
    spec_cfg = DSparkDecodingConfig(max_draft_len=5,
                                    speculative_model=str(tmp_path),
                                    target_layer_ids=[3, 2, 1])

    with pytest.raises(ValueError, match="must match the checkpoint"):
        TorchLlmArgs(
            model="/tmp/dummy_model",
            skip_tokenizer_init=True,
            speculative_config=spec_cfg,
        )


@pytest.mark.cpu_only
def test_dspark_requires_speculative_model():
    # Unset speculative_model means "load the draft from the target", as it
    # does for MTP. /tmp/dummy_model carries no mtp.* draft weights, so that
    # must fail fast at config validation instead of raising an opaque
    # TypeError deep inside engine construction.
    spec_cfg = DSparkDecodingConfig(max_draft_len=5)

    with pytest.raises(ValueError, match="speculative_model is unset"):
        TorchLlmArgs(
            model="/tmp/dummy_model",
            skip_tokenizer_init=True,
            speculative_config=spec_cfg,
        )


@pytest.mark.cpu_only
def test_dspark_requires_positive_max_draft_len(tmp_path):
    (tmp_path / "config.json").write_text('{"dspark_block_size": 5}')
    spec_cfg = DSparkDecodingConfig(speculative_model=str(tmp_path))

    with pytest.raises(ValueError, match="max_draft_len must be > 0"):
        TorchLlmArgs(
            model="/tmp/dummy_model",
            skip_tokenizer_init=True,
            speculative_config=spec_cfg,
        )


@pytest.mark.cpu_only
def test_dspark_ancestral_draft_sampling_rejects_embedded_drafter(tmp_path):
    (tmp_path / "config.json").write_text('{"model_type": "deepseek_v4"}')
    spec_cfg = DSparkDecodingConfig(max_draft_len=5,
                                    speculative_model=str(tmp_path),
                                    use_rejection_sampling=True,
                                    use_ancestral_draft_sampling=True)

    with pytest.raises(ValueError, match="drafter embedded in the target"):
        TorchLlmArgs(
            model="/tmp/dummy_model",
            skip_tokenizer_init=True,
            speculative_config=spec_cfg,
        )


@pytest.mark.cpu_only
def test_post_processor_hook_rejected_with_skip_tokenizer_init():
    """post_processor_hook + skip_tokenizer_init must fail fast.

    The hook is a text-based guardrail; pairing it with skip_tokenizer_init (no
    detokenized text) must be rejected rather than silently disabling it.
    """
    with pytest.raises(ValidationError, match="skip_tokenizer_init"):
        TorchLlmArgs(model="/tmp/dummy_model",
                     skip_tokenizer_init=True,
                     post_processor_hook="my_pkg.guardrail.Hook")
    # skip_tokenizer_init alone (no hook) is still fine.
    TorchLlmArgs(model="/tmp/dummy_model", skip_tokenizer_init=True)


@pytest.mark.cpu_only
class TestModelDefaults:
    """Test suite for model-specific default overrides functionality."""

    @pytest.mark.parametrize("key", [None, b"deployment-key"])
    def test_model_defaults_preserve_private_transceiver_key(self, key):
        config = CacheTransceiverConfig(backend="NIXL",
                                        transceiver_runtime="PYTHON")
        config._rank_info_auth_key = key
        args = TorchLlmArgs(model="/tmp/dummy_model",
                            cache_transceiver_config=config)

        applied = apply_model_defaults_to_llm_args(
            args, {"enable_chunked_prefill": False})

        assert applied == {"enable_chunked_prefill": False}
        assert args.cache_transceiver_config._rank_info_auth_key == key
        assert args.cache_transceiver_config.backend == "NIXL"
        assert args.cache_transceiver_config.transceiver_runtime == "PYTHON"
        assert "_rank_info_auth_key" not in args.model_dump(
        )["cache_transceiver_config"]

    @pytest.mark.parametrize(
        "model,sm,backend,mtp,expected_backend,expected_scratch",
        [
            ("gemma3", 80, None, False, "TRTLLM", False),
            ("gemma3", 86, None, False, "TRTLLM", False),
            ("gemma3", 89, "trtllm", False, "trtllm", False),
            ("gemma3", 90, None, False, "TRTLLM", True),
            ("gemma3", 100, None, False, "TRTLLM", True),
            ("gemma3", 103, None, False, "TRTLLM", True),
            ("gemma3", 120, None, False, "TRTLLM", False),
            ("gemma3", 121, None, False, "TRTLLM", False),
            ("gemma3", 100, "trtllm", False, "trtllm", True),
            ("gemma3", 100, "FLASHINFER", False, "FLASHINFER", False),
            ("gemma3", 100, "VANILLA", False, "VANILLA", False),
            ("gemma4", 100, None, False, "TRTLLM", True),
            ("gemma4", 90, None, False, "FLASHINFER", False),
            ("gemma4", 100, "FLASHINFER", False, "FLASHINFER", False),
            ("gemma4", 90, "TRTLLM", False, "TRTLLM", True),
            ("gemma4", 86, "TRTLLM", False, "TRTLLM", False),
            ("gemma4", 120, None, False, "FLASHINFER", False),
            ("gemma4", 120, "TRTLLM", False, "TRTLLM", False),
            ("gemma4", 100, "trtllm", False, "trtllm", True),
            ("gemma4", 100, None, True, "FLASHINFER", False),
            ("gemma4", 100, "TRTLLM", True, "TRTLLM", False),
            ("gemma3_vlm", 100, None, False, "FLASHINFER", False),
            ("gemma4_vlm", 100, None, False, "TRTLLM", False),
            ("gemma4_unified", 100, None, False, "TRTLLM", False),
        ],
    )
    @pytest.mark.parametrize("kv_setting",
                             ["omitted", "dict", "object", "opt_out"])
    @pytest.mark.parametrize("enable_block_reuse", [False, True])
    def test_gemma_scratch_defaults(self, monkeypatch: pytest.MonkeyPatch,
                                    model: str, sm: int, backend: str | None,
                                    mtp: bool, expected_backend: str,
                                    expected_scratch: bool, kv_setting: str,
                                    enable_block_reuse: bool) -> None:
        from tensorrt_llm._torch.models.modeling_gemma3vl import Gemma3VLM
        from tensorrt_llm._torch.models.modeling_gemma4 import Gemma4ForCausalLM
        from tensorrt_llm._torch.models.modeling_gemma4_unified import \
            Gemma4UnifiedForConditionalGeneration
        from tensorrt_llm._torch.models.modeling_gemma4mm import \
            Gemma4ForConditionalGeneration

        model_cls = {
            "gemma3": Gemma3ForCausalLM,
            "gemma3_vlm": Gemma3VLM,
            "gemma4": Gemma4ForCausalLM,
            "gemma4_vlm": Gemma4ForConditionalGeneration,
            "gemma4_unified": Gemma4UnifiedForConditionalGeneration,
        }[model]
        monkeypatch.setattr(
            "tensorrt_llm._torch.attention.backends.trtllm.get_sm_version",
            lambda: sm)
        monkeypatch.setattr(
            "tensorrt_llm._torch.models.modeling_gemma4.is_sm_100f",
            lambda: 100 <= sm < 110)
        kwargs = {}
        if backend is not None:
            kwargs["attn_backend"] = backend
        if mtp:
            kwargs["speculative_config"] = MTPDecodingConfig(max_draft_len=1)
        if kv_setting != "omitted":
            kv_config = {"enable_block_reuse": enable_block_reuse}
            if kv_setting == "opt_out":
                kv_config["enable_swa_scratch_reuse"] = False
            kwargs["kv_cache_config"] = (KvCacheConfig(
                **kv_config) if kv_setting == "object" else kv_config)
        args = TorchLlmArgs(model="/tmp/dummy_model", **kwargs)
        if hasattr(model_cls, "get_model_defaults"):
            with patch("tensorrt_llm.logger.logger.info") as log_info:
                defaults = model_cls.get_model_defaults(args)
            log_info.assert_not_called()
            apply_model_defaults_to_llm_args(args, defaults)

        assert args.attn_backend == expected_backend
        assert args.kv_cache_config.enable_swa_scratch_reuse == (
            expected_scratch and kv_setting != "opt_out"
            and not args.kv_cache_config.enable_block_reuse)
        if kv_setting != "omitted":
            assert args.kv_cache_config.enable_block_reuse is enable_block_reuse
        elif model == "gemma3_vlm":
            assert args.kv_cache_config.enable_block_reuse is False

    @pytest.mark.parametrize("model", ["gemma3", "gemma4"])
    @pytest.mark.parametrize("kv_setting", ["dict", "object"])
    @pytest.mark.parametrize("enable_block_reuse", [False, True])
    @pytest.mark.parametrize("scratch", [None, False, True])
    def test_gemma_scratch_reuse_opt_in(self, monkeypatch: pytest.MonkeyPatch,
                                        model: str, kv_setting: str,
                                        enable_block_reuse: bool,
                                        scratch: bool | None) -> None:
        from tensorrt_llm._torch.models.modeling_gemma4 import Gemma4ForCausalLM

        monkeypatch.setattr(
            "tensorrt_llm._torch.attention.backends.trtllm.get_sm_version",
            lambda: 100)
        monkeypatch.setattr(
            "tensorrt_llm._torch.models.modeling_gemma4.is_sm_100f",
            lambda: True)
        kv_config = {"enable_block_reuse": enable_block_reuse}
        if scratch is not None:
            kv_config["enable_swa_scratch_reuse"] = scratch
        args = TorchLlmArgs(
            model="/tmp/dummy_model",
            kv_cache_config=KvCacheConfig(
                **kv_config) if kv_setting == "object" else kv_config)
        model_cls = Gemma3ForCausalLM if model == "gemma3" else Gemma4ForCausalLM
        with patch("tensorrt_llm.logger.logger.info") as log_info:
            defaults = model_cls.get_model_defaults(args)
        apply_model_defaults_to_llm_args(args, defaults)

        assert args.kv_cache_config.enable_swa_scratch_reuse is (
            not enable_block_reuse if scratch is None else scratch)
        log_info.assert_not_called()

    def test_compute_applied_llm_defaults_simple_field(self):
        model_defaults = {"enable_chunked_prefill": False}
        llm_args = TorchLlmArgs(model="/tmp/dummy_model")
        applied = apply_model_defaults_to_llm_args(llm_args, model_defaults)
        assert applied == model_defaults

    def test_applied_defaults_leave_other_fields_unset(self):
        llm_args = TorchLlmArgs(model="/tmp/dummy_model", max_batch_size=8)
        before = set(llm_args.model_fields_set)
        apply_model_defaults_to_llm_args(llm_args, {
            "enable_chunked_prefill": False,
            "max_batch_size": 4,
        })
        assert llm_args.max_batch_size == 8
        assert not llm_args.enable_chunked_prefill
        assert llm_args.model_fields_set == before | {"enable_chunked_prefill"}
        assert "modeling_v2" not in llm_args.model_fields_set

    @pytest.mark.parametrize("as_object", [False, True], ids=["dict", "object"])
    def test_applied_defaults_leave_nested_fields_unset(
            self, as_object: bool) -> None:
        """Nested configs keep only the fields the user set or a default applied."""
        kv_cache_config = (KvCacheConfig(
            free_gpu_memory_fraction=0.5) if as_object else {
                "free_gpu_memory_fraction": 0.5
            })
        llm_args = TorchLlmArgs(
            model="/tmp/dummy_model",
            kv_cache_config=kv_cache_config,
            sparse_attention_config={
                "algorithm": "deepseek_v4",
                "index_n_heads": 64,
            },
        )
        sparse_before = set(llm_args.sparse_attention_config.model_fields_set)
        assert "index_topk" not in sparse_before
        scheduler_before = set(llm_args.scheduler_config.model_fields_set)
        apply_model_defaults_to_llm_args(
            llm_args, {
                "kv_cache_config": {
                    "tokens_per_block": 128,
                    "free_gpu_memory_fraction": 0.9,
                }
            })
        assert llm_args.kv_cache_config.free_gpu_memory_fraction == 0.5
        assert llm_args.kv_cache_config.tokens_per_block == 128
        assert llm_args.kv_cache_config.model_fields_set == {
            "free_gpu_memory_fraction", "tokens_per_block"
        }
        assert llm_args.sparse_attention_config.model_fields_set == sparse_before
        assert llm_args.scheduler_config.model_fields_set == scheduler_before

    def test_applied_defaults_leave_configs_in_containers_unset(self):
        """Configs held in a dict keep only the fields the user set."""
        llm_args = TorchLlmArgs(model="/tmp/dummy_model",
                                multimodal_config={
                                    "encoder_side_stream_max_ahead": 0,
                                    "encoder_cuda_graph": {
                                        "image": {
                                            "max_batch_size": 4
                                        }
                                    },
                                })
        apply_model_defaults_to_llm_args(llm_args,
                                         {"enable_chunked_prefill": False})
        image = llm_args.multimodal_config.encoder_cuda_graph["image"]
        assert image.max_batch_size == 4
        assert image.model_fields_set == {"max_batch_size"}

    def test_config_object_default_keeps_its_nested_fields_set(self):
        """A default given as a config object counts its nested fields as set."""
        llm_args = TorchLlmArgs(model="/tmp/dummy_model")
        apply_model_defaults_to_llm_args(
            llm_args, {
                "scheduler_config":
                SchedulerConfig(gen_preemption={"tpot_budget": 0.1}),
            })
        scheduler_config = llm_args.scheduler_config
        assert scheduler_config.gen_preemption.tpot_budget == 0.1
        assert scheduler_config.model_fields_set == {"gen_preemption"}
        assert scheduler_config.gen_preemption.model_fields_set == {
            "tpot_budget"
        }
        assert llm_args.model_dump(exclude_unset=True)["scheduler_config"] == {
            "gen_preemption": {
                "tpot_budget": 0.1
            }
        }

    def test_empty_nested_default_counts_as_set(self):
        """An empty nested default still counts as set.

        It constructs the config, so the field must survive
        ``model_dump(exclude_unset=True)``.
        """
        llm_args = TorchLlmArgs(model="/tmp/dummy_model")
        assert llm_args.attention_dp_config is None
        applied = apply_model_defaults_to_llm_args(llm_args,
                                                   {"attention_dp_config": {}})
        assert applied == {"attention_dp_config": {}}
        assert llm_args.attention_dp_config is not None
        assert "attention_dp_config" in llm_args.model_fields_set
        assert "attention_dp_config" in llm_args.model_dump(exclude_unset=True)

    def test_empty_nested_default_under_a_user_setting_applies_nothing(self):
        llm_args = TorchLlmArgs(model="/tmp/dummy_model",
                                attention_dp_config={"enable_balance": True})
        applied = apply_model_defaults_to_llm_args(llm_args,
                                                   {"attention_dp_config": {}})
        assert applied == {}
        assert llm_args.attention_dp_config.enable_balance

    @pytest.mark.parametrize(
        "defaults_dict,should_raise,error_contains",
        [
            # Invalid field name - this will definitely fail
            ({
                "invalid_field_that_does_not_exist": True
            }, True, "invalid_field_that_does_not_exist"),
            # Another invalid field name
            ({
                "non_existent_parameter": 123
            }, True, "non_existent_parameter"),
            # Invalid nested config field type (should be bool, not string)
            ({
                "kv_cache_config": {
                    "enable_block_reuse": "not_a_boolean"
                }
            }, True, "enable_block_reuse"),
            # Invalid nested config with extra fields (extra="forbid")
            ({
                "kv_cache_config": {
                    "enable_block_reuse": True,
                    "made_up_field": 999
                }
            }, True, "made_up_field"),
            # Valid simple field
            ({
                "enable_chunked_prefill": False
            }, False, None),
            # Valid nested config
            ({
                "kv_cache_config": {
                    "enable_block_reuse": False
                }
            }, False, None),
            # Valid with type coercion (Pydantic will convert string to bool)
            (
                {
                    "enable_chunked_prefill": "false"
                },  # String will be coerced to bool
                False,
                None),
        ])
    def test_model_defaults_validation(self, defaults_dict, should_raise,
                                       error_contains):
        # Use a dummy model path for testing (doesn't need to exist for validation)
        llm_args = TorchLlmArgs(model="/tmp/dummy_model_for_validation_test")

        if should_raise:
            # Should raise error with expected message when applying invalid defaults
            with pytest.raises(
                (ValueError, AttributeError, ValidationError)) as exc_info:
                apply_model_defaults_to_llm_args(llm_args, defaults_dict)
            assert error_contains in str(exc_info.value)
        else:
            # Should pass validation and apply successfully
            applied = apply_model_defaults_to_llm_args(llm_args, defaults_dict)

            # Check that the applied defaults match what we requested
            # Note: We check 'applied' dict, not llm_args directly, because
            # some fields may have validators that change values
            for key in defaults_dict:
                if key in applied:
                    # The field was applied (not overridden by user)
                    if isinstance(applied[key], dict):
                        # For nested configs, check they're in the applied dict
                        assert key in applied
                    else:
                        # For simple fields, check they're in the applied dict
                        assert key in applied

    def test_mock_model_with_invalid_defaults(self):
        """Test that a model class returning invalid defaults fails during application."""

        # Simulate a model that returns invalid defaults
        class ModelWithBadDefaults:

            @classmethod
            def get_model_defaults(cls, llm_args):
                return {
                    "kv_cache_config": {
                        "enable_block_reuse": "this_should_be_boolean",
                        "max_tokens": "not_a_number"
                    }
                }

        llm_args = TorchLlmArgs(model="/tmp/test")
        bad_defaults = ModelWithBadDefaults.get_model_defaults(llm_args)

        # This should raise ValidationError when trying to apply
        with pytest.raises(ValidationError) as exc_info:
            apply_model_defaults_to_llm_args(llm_args, bad_defaults)

        # Check that the error message is helpful
        error_str = str(exc_info.value)
        assert "enable_block_reuse" in error_str or "max_tokens" in error_str

    def test_user_tactic_supersedes_a_model_backend_default(self):
        """A model's preferred backend yields to a pinned tactic, not the rest."""
        llm_args = TorchLlmArgs(model="/tmp/dummy_model",
                                moe_config=MoeConfig(tactic="Cutlass"))

        applied = apply_model_defaults_to_llm_args(
            llm_args,
            {"moe_config": {
                "backend": "MARLIN",
                "max_num_tokens": 64
            }})

        assert llm_args.moe_config.tactic == "cutlass"
        assert llm_args.moe_config.backend == "AUTO"
        assert llm_args.moe_config.max_num_tokens == 64
        assert applied == {"moe_config": {"max_num_tokens": 64}}

    def test_model_backend_default_applies_without_a_tactic(self):
        llm_args = TorchLlmArgs(model="/tmp/dummy_model")

        applied = apply_model_defaults_to_llm_args(
            llm_args, {"moe_config": {
                "backend": "MARLIN"
            }})

        assert llm_args.moe_config.backend == "MARLIN"
        assert applied == {"moe_config": {"backend": "MARLIN"}}

    def test_tactic_survives_an_unrelated_defaults_rebuild(self):
        """Applying any default rebuilds every nested config from a full dump."""
        llm_args = TorchLlmArgs(model="/tmp/dummy_model",
                                moe_config=MoeConfig(tactic="cutlass"))

        apply_model_defaults_to_llm_args(llm_args,
                                         {"enable_chunked_prefill": False})

        assert llm_args.moe_config.tactic == "cutlass"
        assert llm_args.moe_config.backend == "AUTO"


@pytest.mark.cpu_only
class TestKvCacheManagerV2AutoResolution:
    """Test model preferences for the KV cache manager version."""

    class _PreferV2:

        @classmethod
        def get_preferred_kv_cache_manager_version(cls, pretrained_config=None):
            return "V2"

    class _PreferV1:

        @classmethod
        def get_preferred_kv_cache_manager_version(cls, pretrained_config=None):
            return "V1"

    class _RequireV2:

        @classmethod
        def get_preferred_kv_cache_manager_version(cls, pretrained_config=None):
            return "V2"

        @classmethod
        def requires_kv_cache_manager_v2(cls, pretrained_config=None):
            return True

    @pytest.mark.parametrize(
        "kind,dtype,checkpoint_dtype,backend,setting,expected",
        [
            ("m3", "nvfp4", "FP8", "TRTLLM", "auto", True),
            ("mla", "nvfp4", "FP8", "TRTLLM", "auto", True),
            ("mla", "auto", "NVFP4", "TRTLLM", "auto", True),
            ("mla", "nvfp4", "FP8", "TRTLLM", False, False),
            ("mla", "nvfp4", "FP8", "FLASHINFER", "auto", False),
            ("dense", "nvfp4", "FP8", "TRTLLM", "auto", False),
        ],
    )
    def test_nvfp4_resolution_preserves_frozen_checkpoint_config(
        self,
        monkeypatch: pytest.MonkeyPatch,
        kind: str,
        dtype: str,
        checkpoint_dtype: str,
        backend: str,
        setting: bool | str,
        expected: bool,
    ) -> None:
        """Resolve KV policy without mutating a loader's frozen config or scales."""
        pretrained_config = PretrainedConfig(
            architectures=["TestFrozenConfigForCausalLM"],
            kv_lora_rank=512 if kind == "mla" else None,
            qk_rope_head_dim=64 if kind == "mla" else None,
        )
        config = ModelConfig(
            pretrained_config=pretrained_config,
            quant_config=QuantConfig(kv_cache_quant_algo=checkpoint_dtype),
            quant_config_dict={
                "model.layers.0.self_attn.qkv_proj":
                QuantConfig(kv_cache_quant_algo=checkpoint_dtype)
            },
            attn_backend="FLASHINFER",
        )
        config._frozen = True
        loader = create_autospec(HfCheckpointLoader,
                                 instance=True,
                                 spec_set=True)
        loader.load_config.return_value = config
        model_cls = self._PreferV2 if kind == "m3" else self._PreferV1
        monkeypatch.setattr(model_loader_mod.AutoModelForCausalLM,
                            "_resolve_class", (lambda _: model_cls))
        args = TorchLlmArgs(
            model="/tmp/dummy_model",
            attn_backend=backend,
            kv_cache_config=KvCacheConfig(dtype=dtype,
                                          use_kv_cache_manager_v2=setting),
            sparse_attention_config=(
                llm_args_mod.MiniMaxM3SparseAttentionConfig(
                    implementation="msa") if kind == "m3" else None),
        )

        model_loader_mod.ModelLoader.load_config_and_apply_defaults(
            "/tmp/dummy_model", args, loader)

        assert args.kv_cache_config.use_kv_cache_manager_v2 is expected
        assert config._frozen
        assert config.attn_backend == "FLASHINFER"
        assert config.sparse_attention_config is None
        assert config.quant_config.kv_cache_quant_algo == checkpoint_dtype
        assert all(layer.kv_cache_quant_algo == checkpoint_dtype
                   for layer in config.quant_config_dict.values())
        with pytest.raises(AttributeError, match="instance is frozen"):
            config.attn_backend = "TRTLLM"

    def test_auto_uses_model_preference(self):
        kv_cache_config = KvCacheConfig(use_kv_cache_manager_v2="auto")
        llm_args = TorchLlmArgs(model="/tmp/dummy_model",
                                kv_cache_config=kv_cache_config)

        _resolve_kv_cache_manager_v2_auto(llm_args, self._PreferV2)

        assert llm_args.kv_cache_config.use_kv_cache_manager_v2 is True

    def test_auto_without_preference_falls_back_to_v1(self):
        llm_args = TorchLlmArgs(
            model="/tmp/dummy_model",
            kv_cache_config=KvCacheConfig(use_kv_cache_manager_v2="auto"),
        )

        _resolve_kv_cache_manager_v2_auto(llm_args)

        assert llm_args.kv_cache_config.use_kv_cache_manager_v2 is False

        v1_args = TorchLlmArgs(
            model="/tmp/dummy_model",
            kv_cache_config=KvCacheConfig(
                use_kv_cache_manager_v2="auto",
                disagg_gen_prealloc_tokens=96,
            ),
        )
        with pytest.raises(ValueError,
                           match="disagg_gen_prealloc_tokens requires"):
            _resolve_kv_cache_manager_v2_auto(v1_args)

        v2_args = TorchLlmArgs(
            model="/tmp/dummy_model",
            kv_cache_config=KvCacheConfig(
                use_kv_cache_manager_v2="auto",
                disagg_gen_prealloc_tokens=96,
            ),
        )
        _resolve_kv_cache_manager_v2_auto(v2_args, self._PreferV2)
        assert v2_args.kv_cache_config.use_kv_cache_manager_v2 is True

    @pytest.mark.parametrize(
        ("backend", "runtime"),
        [
            ("NIXL", "CPP"),
            ("UCX", None),
            ("MPI", None),
        ],
    )
    def test_auto_v2_falls_back_for_incompatible_disagg(self, backend, runtime):
        llm_args = TorchLlmArgs(
            model="/tmp/dummy_model",
            kv_cache_config=KvCacheConfig(use_kv_cache_manager_v2="auto"),
            cache_transceiver_config=CacheTransceiverConfig(
                backend=backend, transceiver_runtime=runtime),
        )

        _resolve_kv_cache_manager_v2_auto(llm_args, self._PreferV2)

        assert llm_args.kv_cache_config.use_kv_cache_manager_v2 is False

        if (backend, runtime) == ("NIXL", "CPP"):
            demoted = TorchLlmArgs(
                model="/tmp/dummy_model",
                kv_cache_config=KvCacheConfig(
                    use_kv_cache_manager_v2="auto",
                    disagg_gen_prealloc_tokens=96,
                ),
                cache_transceiver_config=CacheTransceiverConfig(
                    backend=backend, transceiver_runtime=runtime),
            )
            with pytest.raises(ValueError,
                               match="disagg_gen_prealloc_tokens requires"):
                _resolve_kv_cache_manager_v2_auto(demoted, self._PreferV2)

    def test_auto_v2_keeps_python_nixl_preference(self):
        llm_args = TorchLlmArgs(
            model="/tmp/dummy_model",
            kv_cache_config=KvCacheConfig(use_kv_cache_manager_v2="auto"),
            cache_transceiver_config=CacheTransceiverConfig(
                backend="NIXL", transceiver_runtime="PYTHON"),
        )

        _resolve_kv_cache_manager_v2_auto(llm_args, self._PreferV2)

        assert llm_args.kv_cache_config.use_kv_cache_manager_v2 is True

    def test_auto_v1_rejects_v2_only_disk_options(self, tmp_path):
        base = dict(disk_cache_path=str(tmp_path),
                    disk_cache_size=1 << 20,
                    host_cache_size=0)
        wb_opts = dict(base, disk_io_threads=4, disk_write_behind_mib=64)

        with pytest.raises(ValidationError,
                           match="requires use_kv_cache_manager_v2"):
            KvCacheConfig(**wb_opts, use_kv_cache_manager_v2=False)

        with pytest.raises(ValidationError,
                           match="enable_disagg_completion_reservation"):
            KvCacheConfig(**wb_opts,
                          enable_disagg_completion_reservation=True,
                          use_kv_cache_manager_v2="auto")

        for kv_opts, model_cls, transceiver, pattern in (
            (wb_opts, None, None, "disk_io_threads, disk_write_behind_mib"),
            (wb_opts, self._PreferV2,
             CacheTransceiverConfig(backend="NIXL", transceiver_runtime="CPP"),
             "disk_io_threads, disk_write_behind_mib"),
            (dict(base, disk_io_threads=4), None, None, "disk_io_threads"),
        ):
            args = TorchLlmArgs(
                model="/tmp/dummy_model",
                kv_cache_config=KvCacheConfig(**kv_opts,
                                              use_kv_cache_manager_v2="auto"),
                cache_transceiver_config=transceiver,
            )
            with pytest.raises(
                    ValueError,
                    match=
                    f"{pattern} requires KV cache manager v2.*resolved to V1"):
                _resolve_kv_cache_manager_v2_auto(args, model_cls)
            assert args.kv_cache_config.use_kv_cache_manager_v2 == "auto"

        v2_args = TorchLlmArgs(
            model="/tmp/dummy_model",
            kv_cache_config=KvCacheConfig(**wb_opts,
                                          use_kv_cache_manager_v2="auto"),
        )
        assert _resolve_kv_cache_manager_v2_auto(v2_args,
                                                 self._PreferV2) is True
        assert v2_args.kv_cache_config.use_kv_cache_manager_v2 is True

        default_zero_args = TorchLlmArgs(
            model="/tmp/dummy_model",
            kv_cache_config=KvCacheConfig(**base,
                                          disk_write_behind_mib=0,
                                          use_kv_cache_manager_v2="auto"),
        )
        assert _resolve_kv_cache_manager_v2_auto(default_zero_args) is False
        assert default_zero_args.kv_cache_config.use_kv_cache_manager_v2 is False

    @pytest.mark.parametrize(
        "cache_transceiver_config",
        [
            pytest.param(None, id="aggregated"),
            pytest.param(CacheTransceiverConfig(backend="NIXL",
                                                transceiver_runtime="PYTHON"),
                         id="disagg-nixl-python"),
        ],
    )
    def test_required_v2_resolves_on_supported_routes(
            self,
            cache_transceiver_config: CacheTransceiverConfig | None) -> None:
        llm_args = TorchLlmArgs(
            model="/tmp/dummy_model",
            kv_cache_config=KvCacheConfig(use_kv_cache_manager_v2="auto"),
            cache_transceiver_config=cache_transceiver_config)

        assert _resolve_kv_cache_manager_v2_auto(llm_args,
                                                 self._RequireV2) is True
        assert llm_args.kv_cache_config.use_kv_cache_manager_v2 is True

    @pytest.mark.parametrize(("backend", "runtime"), [
        pytest.param("NIXL", "CPP", id="nixl-cpp"),
        pytest.param("UCX", "PYTHON", id="ucx-python"),
    ])
    def test_required_v2_refuses_incompatible_disagg(self, backend: str,
                                                     runtime: str) -> None:
        """A required V2 is refused on the demotion arm, never demoted."""
        llm_args = TorchLlmArgs(
            model="/tmp/dummy_model",
            kv_cache_config=KvCacheConfig(use_kv_cache_manager_v2="auto"),
            cache_transceiver_config=CacheTransceiverConfig(
                backend=backend, transceiver_runtime=runtime),
        )

        with pytest.raises(ValueError) as excinfo:
            _resolve_kv_cache_manager_v2_auto(llm_args, self._RequireV2)

        message = str(excinfo.value)
        assert self._RequireV2.__name__ in message
        assert "requires KV cache manager v2" in message
        assert "backend='NIXL'" in message
        assert "transceiver_runtime='PYTHON'" in message

    def test_required_v2_rejects_explicit_v1(self):
        llm_args = TorchLlmArgs(
            model="/tmp/dummy_model",
            kv_cache_config=KvCacheConfig(use_kv_cache_manager_v2=False))

        with pytest.raises(ValueError, match="use_kv_cache_manager_v2=False"):
            _resolve_kv_cache_manager_v2_auto(llm_args, self._RequireV2)

    def test_routing_only_recurrent_manager_requires_v2(
            self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Routing-only recurrent families resolve 'auto' to V2 and reject V1."""
        from types import SimpleNamespace

        from tensorrt_llm._torch.modeling_v2 import _router_index

        class _RoutingOnlyManager:
            pass

        arch = "RoutingOnlyRecurrentForCausalLM"
        _router_index.registered_routes()
        monkeypatch.setattr(_router_index, "_RECURRENT_KV_CACHE_MANAGERS",
                            dict(_router_index._RECURRENT_KV_CACHE_MANAGERS))

        @_router_index.recurrent_kv_cache_managers(arch)
        def _declare_manager(_config: object) -> type:
            return _RoutingOnlyManager

        pretrained_config = SimpleNamespace(architectures=[arch])

        auto_args = TorchLlmArgs(
            model="/tmp/dummy_model",
            kv_cache_config=KvCacheConfig(use_kv_cache_manager_v2="auto"),
        )
        assert _resolve_kv_cache_manager_v2_auto(
            auto_args, model_cls=None,
            pretrained_config=pretrained_config) is True
        assert auto_args.kv_cache_config.use_kv_cache_manager_v2 is True

        explicit_v1_args = TorchLlmArgs(
            model="/tmp/dummy_model",
            kv_cache_config=KvCacheConfig(use_kv_cache_manager_v2=False),
        )
        with pytest.raises(ValueError, match="requires KV cache manager v2"):
            _resolve_kv_cache_manager_v2_auto(
                explicit_v1_args,
                model_cls=None,
                pretrained_config=pretrained_config)

    @pytest.mark.parametrize(("user_setting", "model_cls"), [
        pytest.param(False, _PreferV2, id="explicit-v1"),
        pytest.param(True, _PreferV1, id="explicit-v2"),
    ])
    def test_explicit_value_overrides_model_preference(self, user_setting,
                                                       model_cls):
        llm_args = TorchLlmArgs(
            model="/tmp/dummy_model",
            kv_cache_config=KvCacheConfig(use_kv_cache_manager_v2=user_setting))

        _resolve_kv_cache_manager_v2_auto(llm_args, model_cls)

        assert llm_args.kv_cache_config.use_kv_cache_manager_v2 is user_setting

    def test_registered_models_prefer_v2(self) -> None:
        from tensorrt_llm._torch.models.modeling_utils import \
            get_registered_model_class

        architectures = (
            "LlamaForCausalLM",
            "Llama4ForConditionalGeneration",
            "DeepseekV3ForCausalLM",
            "DeepseekV32ForCausalLM",
            "GlmMoeDsaForCausalLM",
            "Glm5NextForCausalLM",
            "Glm5NextForConditionalGeneration",
            "GptOssForCausalLM",
            "MistralLarge3ForCausalLM",
            "DeepseekV4ForCausalLM",
            "KimiK25ForConditionalGeneration",
            "MiniMaxM2ForCausalLM",
            "NemotronHForCausalLM",
            "NemotronHPuzzleForCausalLM",
            "Qwen3NextForCausalLM",
            "Qwen3_5MoeForCausalLM",
            "Qwen3_5ForCausalLM",
            "Qwen3_5MoeForConditionalGeneration",
            "Qwen3_5ForConditionalGeneration",
            "MiniMaxM3SparseForCausalLM",
            "MiniMaxM3SparseForConditionalGeneration",
            "Gemma3ForCausalLM",
            "Gemma3ForConditionalGeneration",
            "Gemma4ForCausalLM",
            "Gemma4ForConditionalGeneration",
            "Gemma4UnifiedForConditionalGeneration",
            "NemotronH_Nano_VL_V2",
            "NemotronH_Nano_Omni_Reasoning_V3",
            "NemotronH_Omni_Reasoning_V3",
        )
        for architecture in architectures:
            model_cls = get_registered_model_class(architecture)
            assert model_cls is not None
            assert model_cls.get_preferred_kv_cache_manager_version() == "V2"

    @pytest.mark.parametrize("timeout_ms", [10000, None])
    def test_registered_models_keep_v2_on_nixl(self, timeout_ms) -> None:
        """Models preferring V2 and the Python transceiver keep V2 on NIXL.

        Both sentinels start at 'auto'; production resolves the transceiver
        runtime first, then the KV cache manager. MiniMax-M2 is absent from
        this list: it silently resolves to V1 on this route (its
        disaggregated serving is unvalidated -- the missing preference is
        deliberate).

        Even with an unsupported infinite timeout, the model preference must
        survive resolution; transceiver creation validates the timeout later.
        """
        from tensorrt_llm._torch.models.modeling_utils import \
            get_registered_model_class

        architectures = (
            "Llama4ForConditionalGeneration",
            "DeepseekV3ForCausalLM",
            "DeepseekV32ForCausalLM",
            "GlmMoeDsaForCausalLM",
            "Glm5NextForCausalLM",
            "Glm5NextForConditionalGeneration",
            "MistralLarge3ForCausalLM",
            "GptOssForCausalLM",
            "KimiK25ForConditionalGeneration",
            "NemotronHForCausalLM",
            "NemotronHPuzzleForCausalLM",
            "Qwen3NextForCausalLM",
            "Qwen3_5MoeForCausalLM",
            "Qwen3_5ForCausalLM",
            "Qwen3_5MoeForConditionalGeneration",
            "Qwen3_5ForConditionalGeneration",
            "DeepseekV4ForCausalLM",
            "MiniMaxM3SparseForCausalLM",
            "MiniMaxM3SparseForConditionalGeneration",
            "Gemma3ForCausalLM",
            "Gemma3ForConditionalGeneration",
            "Gemma4ForCausalLM",
            "Gemma4ForConditionalGeneration",
            "Gemma4UnifiedForConditionalGeneration",
            "NemotronH_Nano_VL_V2",
            "NemotronH_Nano_Omni_Reasoning_V3",
            "NemotronH_Omni_Reasoning_V3",
        )
        for architecture in architectures:
            model_cls = get_registered_model_class(architecture)
            assert model_cls is not None, architecture

            llm_args = TorchLlmArgs(
                model="/tmp/dummy_model",
                cache_transceiver_config=CacheTransceiverConfig(
                    backend="NIXL",
                    transceiver_runtime="auto",
                    kv_transfer_timeout_ms=timeout_ms),
            )
            _resolve_transceiver_runtime_auto(llm_args, model_cls)
            assert _resolve_kv_cache_manager_v2_auto(
                llm_args, model_cls) is True, architecture
            assert (llm_args.cache_transceiver_config.transceiver_runtime ==
                    "PYTHON"), architecture


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "offload_field",
    ["cold_tier_offload_min_priority", "secondary_offload_min_priority"])
def test_KvCacheConfig_declaration(offload_field: str) -> None:
    assert KvCacheConfig().mamba_state_cache_interval is None
    assert KvCacheConfig().mamba_state_config.periodic_snapshot_interval == 0
    assert KvCacheConfig().kv_cache_event_hash_algo == "auto"
    assert KvCacheConfig().block_reuse_config == BlockReuseConfig()
    assert KvCacheConfig().enable_swa_scratch_reuse is False
    assert KvCacheConfig().use_kv_cache_manager_v2 is True
    assert KvCacheConfig(
        use_kv_cache_manager_v2=True).use_kv_cache_manager_v2 is True
    assert KvCacheConfig(
        use_kv_cache_manager_v2=False).use_kv_cache_manager_v2 is False
    with pytest.raises(ValidationError, match="use_kv_cache_manager_v2"):
        KvCacheConfig(use_kv_cache_manager_v2="invalid")
    with pytest.raises(ValidationError, match="max_util_for_resume"):
        KvCacheConfig(max_util_for_resume=0)

    config = KvCacheConfig(enable_block_reuse=True,
                           max_tokens=1024,
                           max_attention_window=[1024, 1024, 1024],
                           free_gpu_memory_fraction=0.5,
                           host_cache_size=1024,
                           disk_cache_size=2048,
                           disk_cache_path="/tmp",
                           cross_kv_cache_fraction=0.5,
                           **{offload_field: 1},
                           event_buffer_max_size=0,
                           kv_cache_event_hash_algo="v2_sha256_64",
                           enable_swa_scratch_reuse=True,
                           enable_partial_reuse=True,
                           copy_on_partial_reuse=True,
                           mamba_state_config=MambaStateConfig(
                               periodic_snapshot_interval=0,
                               additional_snapshot_offsets_from_start=[128],
                               additional_snapshot_offsets_from_end=[0, 32],
                           ),
                           pool_ratio=[0.25, 0.75],
                           avg_seq_len=2048,
                           block_reuse_config=BlockReuseConfig(
                               policy="per_request", max_num_turns=2),
                           attention_dp_events_gather_period_ms=10)

    pybind_config = config._to_pybind()
    assert pybind_config.enable_block_reuse == True
    assert pybind_config.max_tokens == 1024
    assert pybind_config.max_attention_window == [1024, 1024, 1024]
    assert pybind_config.free_gpu_memory_fraction == 0.5
    assert pybind_config.host_cache_size == 1024
    assert config.disk_cache_size == 2048
    assert config.disk_cache_path == "/tmp"
    assert config.enable_swa_scratch_reuse is True
    assert KvCacheConfig().enable_swa_scratch_reuse is False
    assert pybind_config.cross_kv_cache_fraction == 0.5
    assert pybind_config.secondary_offload_min_priority == 1
    assert config.cold_tier_offload_min_priority == 1
    dumped = config.model_dump(exclude_unset=True)
    assert dumped["cold_tier_offload_min_priority"] == 1
    assert "secondary_offload_min_priority" not in dumped
    assert KvCacheConfig.model_validate_json(
        config.model_dump_json()).cold_tier_offload_min_priority == 1
    assert pybind_config.event_buffer_max_size == 0
    assert config.kv_cache_event_hash_algo == "v2_sha256_64"
    assert config.pool_ratio == [0.25, 0.75]
    assert config.avg_seq_len == 2048
    assert config.block_reuse_config.policy == "per_request"
    assert config.block_reuse_config.max_num_turns == 2
    assert config.mamba_state_config.periodic_snapshot_interval == 0
    assert config.mamba_state_config.additional_snapshot_offsets_from_start == [
        128
    ]
    assert config.mamba_state_config.additional_snapshot_offsets_from_end == [
        0, 32
    ]
    assert not hasattr(pybind_config, "pool_ratio")
    assert not hasattr(pybind_config, "avg_seq_len")
    assert not hasattr(pybind_config, "block_reuse_config")
    assert not hasattr(pybind_config, "enable_swa_scratch_reuse")
    assert KvCacheConfig(
        kv_cache_event_hash_algo="auto").kv_cache_event_hash_algo == "auto"
    assert KvCacheConfig(kv_cache_event_hash_algo="v1_block_key"
                         ).kv_cache_event_hash_algo == "v1_block_key"
    assert KvCacheConfig(kv_cache_event_hash_algo="v2_sha256"
                         ).kv_cache_event_hash_algo == "v2_sha256"
    assert KvCacheConfig(kv_cache_event_hash_algo="v2_sha256_64"
                         ).kv_cache_event_hash_algo == "v2_sha256_64"
    assert pybind_config.enable_partial_reuse == True
    assert pybind_config.copy_on_partial_reuse == True
    assert pybind_config.attention_dp_events_gather_period_ms == 10
    assert BlockReuseConfig(
        policy="per_conversation").policy == "per_conversation"
    with pytest.raises(ValidationError):
        BlockReuseConfig(policy="invalid")
    with pytest.raises(ValidationError):
        BlockReuseConfig(max_num_turns=0)
    assert BlockReuseConfig(policy="per_conversation",
                            drop_extended_turns=True).drop_extended_turns
    with pytest.raises(ValidationError, match="drop_extended_turns"):
        BlockReuseConfig(drop_extended_turns=True)


@pytest.mark.cpu_only
def test_KvCacheConfig_defer_generation_only_release():
    assert KvCacheConfig().defer_generation_only_release is False
    for v2 in (True, "auto"):
        assert KvCacheConfig(
            defer_generation_only_release=True,
            use_kv_cache_manager_v2=v2).defer_generation_only_release is True
    assert KvCacheConfig(use_kv_cache_manager_v2=False,
                         defer_generation_only_release=False)
    with pytest.raises(ValidationError,
                       match="defer_generation_only_release requires"):
        KvCacheConfig(defer_generation_only_release=True,
                      use_kv_cache_manager_v2=False)


@pytest.mark.cpu_only
def test_KvCacheConfig_disagg_completion_reservation() -> None:
    assert KvCacheConfig().enable_disagg_completion_reservation is False
    field = KvCacheConfig.model_fields["enable_disagg_completion_reservation"]
    assert field.json_schema_extra["status"] == "prototype"

    config = KvCacheConfig(host_cache_size=0,
                           enable_disagg_completion_reservation=True)
    assert config.enable_disagg_completion_reservation is True
    assert KvCacheConfig.model_validate(
        config.model_dump()).enable_disagg_completion_reservation is True
    assert KvCacheConfig.model_validate_json(
        config.model_dump_json()).enable_disagg_completion_reservation is True
    # The C++ config has no such field, and the conversion leaves it out.
    pybind_config = config._to_pybind()
    assert pybind_config.host_cache_size == 0
    assert not hasattr(pybind_config, "enable_disagg_completion_reservation")

    # The deployment path: a YAML extra-options file merged into the LLM args.
    merged = update_llm_args_with_extra_dict(
        {"model": "dummy"},
        yaml.safe_load("kv_cache_config:\n"
                       "  host_cache_size: 0\n"
                       "  enable_disagg_completion_reservation: true\n"))
    assert merged[
        "kv_cache_config"].enable_disagg_completion_reservation is True
    with pytest.raises(ValidationError,
                       match="enable_disagg_completion_reservation"):
        KvCacheConfig(enable_disagg_completion_reservation="sometimes")


@pytest.mark.cpu_only
def test_KvCacheConfig_offload_priority_compatibility():
    assert KvCacheConfig().cold_tier_offload_min_priority is None
    for field in ("cold_tier_offload_min_priority",
                  "secondary_offload_min_priority"):
        for threshold in (-1, 101):
            config = KvCacheConfig(**{field: threshold})
            assert config.cold_tier_offload_min_priority == threshold
            assert config._to_pybind(
            ).secondary_offload_min_priority == threshold
    with pytest.raises(ValidationError, match="must match"):
        KvCacheConfig(cold_tier_offload_min_priority=50,
                      secondary_offload_min_priority=40)
    with (patch.object(llm_args_mod.logger, "warning")) as warning:
        config = KvCacheConfig(cold_tier_offload_min_priority="50",
                               secondary_offload_min_priority=50)
    assert config.cold_tier_offload_min_priority == 50
    warning.assert_called_once()
    assert "deprecated" in warning.call_args.args[0]
    with pytest.warns(DeprecationWarning, match="cold_tier"):
        assert config.secondary_offload_min_priority == 50
    config = KvCacheConfig(secondary_offload_min_priority=0)
    config.secondary_offload_min_priority = 50
    assert TorchLlmArgs(model=llama_model_path, kv_cache_config=config
                        ).kv_cache_config.cold_tier_offload_min_priority == 50
    config.cold_tier_offload_min_priority = 80
    assert KvCacheConfig.model_validate(
        config).cold_tier_offload_min_priority == 80


@pytest.mark.cpu_only
@pytest.mark.parametrize("rewind", [0, 1024, 4096])
def test_BlockReuseConfig_swa_endpoint_rewind_round_trip(rewind: int) -> None:
    config = KvCacheConfig.model_validate({
        "use_kv_cache_manager_v2": True,
        "block_reuse_config": {
            "swa_endpoint_rewind_tokens": rewind
        },
    })
    restored = KvCacheConfig.model_validate_json(config.model_dump_json())
    assert restored.block_reuse_config.swa_endpoint_rewind_tokens == rewind
    assert BlockReuseConfig().swa_endpoint_rewind_tokens == 0


@pytest.mark.cpu_only
@pytest.mark.parametrize("policy", ["per_request", "per_conversation"])
def test_BlockReuseConfig_swa_endpoint_rewind_rejects_other_policies(
        policy: str) -> None:
    with pytest.raises(ValidationError, match="swa_endpoint_rewind_tokens"):
        BlockReuseConfig(policy=policy, swa_endpoint_rewind_tokens=1024)
    assert BlockReuseConfig(policy=policy).swa_endpoint_rewind_tokens == 0


@pytest.mark.cpu_only
def test_BlockReuseConfig_swa_endpoint_rewind_rejects_negative() -> None:
    with pytest.raises(ValidationError, match="swa_endpoint_rewind_tokens"):
        BlockReuseConfig(swa_endpoint_rewind_tokens=-1)


@pytest.mark.cpu_only
@pytest.mark.parametrize("disabled",
                         ["enable_block_reuse", "use_kv_cache_manager_v2"])
def test_KvCacheConfig_swa_endpoint_rewind_requires_reuse_and_v2(
        disabled: str) -> None:
    with pytest.raises(ValidationError, match=disabled):
        KvCacheConfig.model_validate({
            disabled: False,
            "block_reuse_config": {
                "swa_endpoint_rewind_tokens": 1024
            },
        })
    assert KvCacheConfig.model_validate({
        disabled: False
    }).block_reuse_config.swa_endpoint_rewind_tokens == 0


@pytest.mark.cpu_only
@pytest.mark.parametrize("preference", [None, "V1", "V2"])
@pytest.mark.parametrize("auto_select", [False, True], ids=["default", "auto"])
def test_swa_endpoint_rewind_manager_selection(preference: str | None,
                                               auto_select: bool) -> None:

    class Model:

        @staticmethod
        def get_preferred_kv_cache_manager_version(
                config: object) -> str | None:
            return preference

    config: dict[str, Any] = {
        "block_reuse_config": {
            "swa_endpoint_rewind_tokens": 1024
        }
    }
    if auto_select:
        config["use_kv_cache_manager_v2"] = "auto"
    args = TorchLlmArgs(model="dummy",
                        kv_cache_config=KvCacheConfig.model_validate(config))
    if not auto_select or preference == "V2":
        assert _resolve_kv_cache_manager_v2_auto(args, Model) is True
    else:
        with pytest.raises(ValueError, match="swa_endpoint_rewind_tokens"):
            _resolve_kv_cache_manager_v2_auto(args, Model)


@pytest.mark.cpu_only
@pytest.mark.parametrize("disabled",
                         ["enable_block_reuse", "use_kv_cache_manager_v2"])
def test_KvCacheConfig_branch_snapshot_requires_reuse_and_v2(
        disabled: str) -> None:
    with pytest.raises(ValidationError, match=disabled):
        KvCacheConfig.model_validate({
            disabled: False,
            "block_reuse_config": {
                "enable_branch_snapshot": True
            },
        })


@pytest.mark.cpu_only
@pytest.mark.parametrize("preference", [None, "V1", "V2"])
def test_branch_snapshot_auto_manager_selection(preference: str | None) -> None:

    class Model:

        @staticmethod
        def get_preferred_kv_cache_manager_version(
                config: object) -> str | None:
            return preference

    args = TorchLlmArgs(
        model="dummy",
        kv_cache_config=KvCacheConfig(
            use_kv_cache_manager_v2="auto",
            block_reuse_config=BlockReuseConfig(enable_branch_snapshot=True)))
    if preference == "V2":
        assert _resolve_kv_cache_manager_v2_auto(args, Model) is True
    else:
        with pytest.raises(ValueError, match="enable_branch_snapshot"):
            _resolve_kv_cache_manager_v2_auto(args, Model)


@pytest.mark.cpu_only
def test_BlockReuseConfig_reports_renamed_policy_field():
    with pytest.raises(ValidationError, match="block_reuse_config\\.policy"):
        KvCacheConfig.model_validate(
            {"block_reuse_config": {
                "block_reuse_policy": "per_request"
            }})


@pytest.mark.cpu_only
def test_MambaStateConfig_defaults_use_independent_lists():
    first = MambaStateConfig()
    second = MambaStateConfig()

    assert first.periodic_snapshot_interval == 0
    first.additional_snapshot_offsets_from_start.append(128)
    first.additional_snapshot_offsets_from_end.append(0)

    assert second.additional_snapshot_offsets_from_start == []
    assert second.additional_snapshot_offsets_from_end == []
    assert public_llmapi.MambaStateConfig is MambaStateConfig


@pytest.mark.cpu_only
def test_MambaStateConfig_rejects_unknown_fields():
    with pytest.raises(ValidationError, match="extra_forbidden"):
        MambaStateConfig(unknown_snapshot_policy=1)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("periodic_snapshot_interval", -1),
        ("additional_snapshot_offsets_from_start", [0]),
        ("additional_snapshot_offsets_from_start", [True]),
        ("additional_snapshot_offsets_from_end", [-1]),
        ("additional_snapshot_offsets_from_end", [1.5]),
    ],
)
def test_MambaStateConfig_rejects_invalid_snapshot_offsets(field, value):
    with pytest.raises(ValidationError, match=field):
        MambaStateConfig(**{field: value})


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("field", "offsets"),
    [
        ("additional_snapshot_offsets_from_start", [128]),
        ("additional_snapshot_offsets_from_end", [0]),
    ],
)
def test_KvCacheConfig_requires_v2_for_additional_snapshot_offsets(
        field, offsets):
    state_config = MambaStateConfig(**{field: offsets})

    with pytest.raises(ValidationError, match="use_kv_cache_manager_v2=True"):
        KvCacheConfig(
            mamba_state_config=state_config,
            use_kv_cache_manager_v2=False,
        )

    config = KvCacheConfig(
        mamba_state_config=state_config,
        use_kv_cache_manager_v2=True,
    )
    assert getattr(config.mamba_state_config, field) == offsets


def test_MambaStateConfig_branch_snapshot_defaults_off():
    assert MambaStateConfig().enable_branch_snapshot is False
    assert MambaStateConfig(
        enable_branch_snapshot=True).enable_branch_snapshot is True


def test_KvCacheConfig_requires_v2_for_branch_snapshots():
    state_config = MambaStateConfig(enable_branch_snapshot=True)

    with pytest.raises(ValidationError, match="use_kv_cache_manager_v2=True"):
        KvCacheConfig(
            mamba_state_config=state_config,
            use_kv_cache_manager_v2=False,
        )

    config = KvCacheConfig(
        mamba_state_config=state_config,
        use_kv_cache_manager_v2=True,
    )
    assert config.mamba_state_config.enable_branch_snapshot is True


def test_KvCacheConfig_keeps_branch_snapshots_under_per_conversation():
    """per_conversation preserves both branch snapshots and periodic intervals for model-level resolution."""
    config = KvCacheConfig(
        block_reuse_config=BlockReuseConfig(policy="per_conversation",
                                            enable_branch_snapshot=True),
        mamba_state_config=MambaStateConfig(periodic_snapshot_interval=64),
    )

    assert config.mamba_state_config.periodic_snapshot_interval == 64
    assert config.block_reuse_config.enable_branch_snapshot is True


@pytest.mark.parametrize("interval", [0, 64])
@pytest.mark.parametrize("enable_branch_snapshot", [False, True])
def test_MambaStateConfig_branch_snapshot_is_orthogonal_to_periodic_interval(
        interval, enable_branch_snapshot):
    state_config = MambaStateConfig(
        periodic_snapshot_interval=interval,
        enable_branch_snapshot=enable_branch_snapshot,
    )

    assert state_config.periodic_snapshot_interval == interval
    assert state_config.enable_branch_snapshot is enable_branch_snapshot


@pytest.mark.cpu_only
def test_KvCacheConfig_migrates_deprecated_mamba_interval(monkeypatch):
    warnings_seen = []
    monkeypatch.setattr(llm_args_mod.logger, "warning",
                        (lambda message: warnings_seen.append(message)))

    config = KvCacheConfig(mamba_state_cache_interval=64)

    assert config.mamba_state_cache_interval == 64
    assert config.mamba_state_config.periodic_snapshot_interval == 64
    assert any("mamba_state_cache_interval' is deprecated" in message
               for message in warnings_seen)
    assert "mamba_state_cache_interval" not in config.model_dump()


@pytest.mark.cpu_only
@pytest.mark.parametrize("enable_block_reuse", [True, False])
def test_KvCacheConfig_migrates_deprecated_mamba_branch_snapshot(
        monkeypatch, enable_block_reuse: bool) -> None:
    warnings_seen = []
    monkeypatch.setattr(llm_args_mod.logger, "warning",
                        (lambda message: warnings_seen.append(message)))

    config = KvCacheConfig(
        enable_block_reuse=enable_block_reuse,
        mamba_state_config=MambaStateConfig(enable_branch_snapshot=True))

    # The old flag had no effect without block reuse, so it is not copied then.
    assert config.block_reuse_config.enable_branch_snapshot is enable_block_reuse
    assert any(
        "mamba_state_config.enable_branch_snapshot' is deprecated" in message
        for message in warnings_seen)
    assert "enable_branch_snapshot" not in config.model_dump(
    )["mamba_state_config"]


@pytest.mark.cpu_only
def test_KvCacheConfig_rejects_conflicting_branch_snapshot_flags() -> None:
    with pytest.raises(ValidationError, match="Cannot set both"):
        KvCacheConfig(
            block_reuse_config=BlockReuseConfig(enable_branch_snapshot=False),
            mamba_state_config=MambaStateConfig(enable_branch_snapshot=True))


def _make_fake_snapshot_model_config(architecture: str) -> SimpleNamespace:
    if architecture == "Qwen3NextForCausalLM":
        pretrained_config = SimpleNamespace(
            architectures=[architecture],
            model_type="qwen3_next",
            hybrid_override_pattern=None,
            num_hidden_layers=2,
            layer_types=["linear_attention", "full_attention"],
            linear_key_head_dim=8,
            linear_conv_kernel_dim=4,
            linear_num_value_heads=4,
            linear_num_key_heads=1,
            linear_value_head_dim=8,
            torch_dtype=torch.bfloat16,
        )
    else:
        pretrained_config = SimpleNamespace(
            architectures=[architecture],
            hybrid_override_pattern=None,
        )
    return SimpleNamespace(
        pretrained_config=pretrained_config,
        quant_config=QuantConfig(),
        modeling_v2_target=None,
    )


@pytest.mark.cpu_only
def test_KvCacheConfig_warns_when_disabling_periodic_conversation_snapshots(
        monkeypatch):
    from unittest.mock import MagicMock

    from tensorrt_llm._torch.pyexecutor import model_loader as model_loader_mod

    warnings_seen = []
    monkeypatch.setattr(model_loader_mod.logger, "warning",
                        (lambda message: warnings_seen.append(message)))

    args = TorchLlmArgs(
        model="/tmp/dummy_model",
        kv_cache_config=KvCacheConfig(
            block_reuse_config=BlockReuseConfig(policy="per_conversation"),
            mamba_state_config=MambaStateConfig(
                periodic_snapshot_interval=64,
                additional_snapshot_offsets_from_end=[0],
            ),
        ),
    )
    fake_cfg = _make_fake_snapshot_model_config("Qwen3NextForCausalLM")

    warnings_seen.clear()
    model_loader_mod._validate_and_adjust_mamba_snapshot_config(fake_cfg, args)

    assert args.kv_cache_config.mamba_state_config.periodic_snapshot_interval == 0
    assert args.kv_cache_config.mamba_state_config.additional_snapshot_offsets_from_end == [
        0
    ]
    assert len(warnings_seen) == 1
    assert "periodic_snapshot_interval=64" in warnings_seen[0]
    assert ("block_reuse_config.policy=per_conversation" in warnings_seen[0])
    assert "setting it to 0" in warnings_seen[0]

    args_midchunk = TorchLlmArgs(
        model="/tmp/dummy_model",
        kv_cache_config=KvCacheConfig(
            block_reuse_config=BlockReuseConfig(policy="per_conversation"),
            mamba_state_config=MambaStateConfig(
                periodic_snapshot_interval=64,
                additional_snapshot_offsets_from_end=[0],
            ),
        ),
    )
    fake_cfg_mc = _make_fake_snapshot_model_config("Qwen3NextForCausalLM")
    fake_cls_mc = MagicMock(supports_periodic_conversation_snapshots=True)
    warnings_seen.clear()
    model_loader_mod._validate_and_adjust_mamba_snapshot_config(
        fake_cfg_mc, args_midchunk, fake_cls_mc)
    assert args_midchunk.kv_cache_config.mamba_state_config.periodic_snapshot_interval == 64
    assert warnings_seen == []


@pytest.mark.cpu_only
def test_update_llm_args_with_empty_options_file(tmp_path):
    yaml_path = tmp_path / "empty.yaml"
    yaml_path.write_text("", encoding="utf-8")
    llm_args = {"model": "dummy"}

    assert update_llm_args_with_extra_options(llm_args,
                                              str(yaml_path)) == llm_args


@pytest.mark.cpu_only
def test_config_file_merge_migrates_legacy_mamba_interval_without_mutating_input(
):
    yaml_dict = {
        "kv_cache_config": {
            "mamba_state_cache_interval": 64,
            "mamba_state_config": {
                "additional_snapshot_offsets_from_end": [0],
            },
        },
    }

    merged = update_llm_args_with_extra_dict({"model": "dummy"}, yaml_dict)

    assert merged[
        "kv_cache_config"].mamba_state_config.periodic_snapshot_interval == 64
    assert merged[
        "kv_cache_config"].mamba_state_config.additional_snapshot_offsets_from_end == [
            0
        ]
    assert yaml_dict["kv_cache_config"]["mamba_state_cache_interval"] == 64


@pytest.mark.cpu_only
def test_config_file_merge_preserves_null_for_field_validation() -> None:
    merged = update_llm_args_with_extra_dict(
        {"attention_dp_config": llm_args_mod.AttentionDpConfig()}, {
            "attention_dp_config": None,
            "moe_config": None
        })

    assert merged["attention_dp_config"] is None
    assert merged["moe_config"] is None
    with pytest.raises(ValidationError):
        TypeAdapter(
            TorchLlmArgs.model_fields["moe_config"].annotation).validate_python(
                merged["moe_config"])


@pytest.mark.cpu_only
def test_config_file_merge_rejects_legacy_and_new_mamba_intervals():
    with pytest.raises(ValueError, match="Cannot set both"):
        update_llm_args_with_extra_dict(
            {"model": "dummy"},
            {
                "kv_cache_config": {
                    "mamba_state_cache_interval": 64,
                    "mamba_state_config": {
                        "periodic_snapshot_interval": 64,
                    },
                },
            },
        )


@pytest.mark.cpu_only
def test_KvCacheConfig_disk_cache_validation(tmp_path):
    config = KvCacheConfig(disk_cache_size=2048, disk_cache_path=str(tmp_path))

    assert config.disk_cache_size == 2048
    assert config.disk_cache_path == str(tmp_path)

    with pytest.raises(ValidationError) as exc_info:
        KvCacheConfig(disk_cache_size=2048)
    assert "disk_cache_path" in str(exc_info.value)


@pytest.mark.cpu_only
def test_KvCacheConfig_remote_cache_validation(tmp_path):
    remote = llm_args_mod.RemoteCacheConfig
    config = KvCacheConfig(
        remote_cache_config={
            "directory": str(tmp_path),
            "transport": {
                "kind": "fabric"
            },
            "level": {
                "size": 200 << 30,
                "pool_ratio": [0.02, 0.98],
                "expected": {
                    "num_donors": 8,
                    "claim_size": 406 << 30
                },
            },
        })
    level = config.remote_cache_config.level
    assert level.size == 200 << 30
    assert level.donor_wait_timeout_s == 900.0
    assert isinstance(config.remote_cache_config.transport,
                      llm_args_mod.RemoteFabricTransportConfig)
    assert config.remote_cache_config.donor is None
    # The default transport is NIXL with its defaults.
    nixl = remote(directory=str(tmp_path), donor={"size": 1 << 30}).transport
    assert isinstance(nixl, llm_args_mod.RemoteNixlTransportConfig)
    assert (nixl.kind, nixl.transfer_timeout_s, nixl.ucx_devices,
            nixl.num_workers) == ("nixl", 30.0, None, None)
    assert (level.io_threads, level.keep_copy_after_restore,
            level.write_through, level.protected_copy_fraction,
            level.staging_buffer_size) == (0, False, False, 1.0, 0)
    # Valid NIXL async remote I/O + write-through configuration.
    async_cfg = KvCacheConfig(
        remote_cache_config={
            "directory": str(tmp_path),
            "transport": {
                "kind": "nixl",
                "num_workers": 4,
            },
            "level": {
                "size": 64 << 30,
                "io_threads": 2,
                "keep_copy_after_restore": True,
                "write_through": True,
                "protected_copy_fraction": 0.5,
                "staging_buffer_size": 256 << 20,
            },
        })
    assert async_cfg.remote_cache_config is not None
    assert isinstance(async_cfg.remote_cache_config.transport,
                      llm_args_mod.RemoteNixlTransportConfig)
    assert async_cfg.remote_cache_config.level is not None
    assert async_cfg.remote_cache_config.transport.num_workers == 4
    assert async_cfg.remote_cache_config.level.io_threads == 2
    assert async_cfg.remote_cache_config.level.keep_copy_after_restore is True
    assert async_cfg.remote_cache_config.level.write_through is True
    assert async_cfg.remote_cache_config.level.protected_copy_fraction == 0.5
    assert async_cfg.remote_cache_config.level.staging_buffer_size == 256 << 20
    assert KvCacheConfig().remote_cache_config is None

    for bad in (
        {},  # neither a donor nor a level
        {
            "level": {
                "size": 1,
                "expected": {
                    "num_donors": 8
                }
            }
        },
            # Each transport's fields only on that transport.
        {
            "donor": {
                "size": 1 << 30
            },
            "transport": {
                "kind": "fabric",
                "ucx_devices": "mlx5_0:1"
            }
        },
        {
            "level": {
                "size": 1
            },
            "transport": {
                "kind": "fabric",
                "transfer_timeout_s": 10.0
            }
        },
        {
            "donor": {
                "size": 1 << 30
            },
            "transport": {
                "kind": "nixl",
                "donor_reserve_size": 8 << 30
            }
        },
        {
            "donor": {
                "size": 1 << 30
            },
            "transport": {
                "kind": "rdma"
            }
        },
        {
            "level": {
                "size": 1,
                "pool_ratio": [0.5, 0.0]
            }
        },
        {
            "donor": {
                "size": 1 << 30
            },
            "transport": {
                "kind": "nixl",
                "ucx_devices": "mlx5_0:2"  # NIXL's UCX backend uses port 1
            }
        },
        {
            "donor": {
                "size": 1 << 30
            },
            "transport": {
                "kind": "nixl",
                "ucx_devices": "mlx5_0:1,,mlx5_1:1"
            }
        },
        {
            "donor": {
                "size": (1 << 30) - 1  # below the donor's 1 GiB chunk
            }
        },
        {
            "level": {
                "size": 0
            }
        },
        {
            "level": {
                "size": 1,
                "donor_wait_timeout_s": 0
            }
        },
        {
            "level": {
                "size": 1
            },
            "transport": {
                "kind": "nixl",
                "transfer_timeout_s": float("inf")
            }
        },
        {
            "level": {
                "size": 1,
                "io_threads": 2
            },
            "transport": {
                "kind": "fabric"
            }
        },
        {
            "level": {
                "size": 1,
                "write_through": True
            }
        },
        {
            "level": {
                "size": 1,
                "io_threads": 2,
                "write_through": True
            },
            "transport": {
                "kind": "fabric"
            }
        },
        {
            "level": {
                "size": 1,
                "io_threads": 257
            }
        },
        {
            "level": {
                "size": 1,
                "protected_copy_fraction": 1.5
            }
        },
        {
            "donor": {
                "size": 1 << 30
            },
            "transport": {
                "kind": "nixl",
                "num_workers": 0
            }
        },
        {
            "donor": {
                "size": 1 << 30
            },
            "transport": {
                "kind": "fabric",
                "num_workers": 2
            }
        },
            # The old flat fields are gone.
        {
            "cache_size": 1
        },
        {
            "donate_size": 1 << 30
        },
    ):
        with pytest.raises(ValidationError):
            remote(directory=str(tmp_path), **bad)
    # A dumped config, defaults included, validates again.
    for good in (
            config.remote_cache_config,
            remote(directory=str(tmp_path), donor={"size": 1 << 30}),
            remote(directory=str(tmp_path),
                   donor={"size": 1 << 30},
                   transport={
                       "kind": "fabric",
                       "donor_reserve_size": 8 << 30
                   }),
    ):
        assert remote(**good.model_dump()) == good
    fabric = remote(directory=str(tmp_path),
                    donor={
                        "size": 1 << 30
                    },
                    transport={
                        "kind": "fabric",
                        "donor_reserve_size": 8 << 30
                    }).transport
    assert isinstance(fabric, llm_args_mod.RemoteFabricTransportConfig)
    assert fabric.donor_reserve_size == 8 << 30
    nixl = remote(directory=str(tmp_path),
                  donor={
                      "size": 1 << 30
                  },
                  transport={
                      "kind": "nixl",
                      "ucx_devices": "rdma_vf_rail{GPU}:1, mlx5_1"
                  }).transport
    assert isinstance(nixl, llm_args_mod.RemoteNixlTransportConfig)
    assert nixl.ucx_devices
    with pytest.raises(ValidationError):
        KvCacheConfig(remote_cache_config={
            "directory": str(tmp_path),
            "donor": {
                "size": 1 << 30
            }
        },
                      use_kv_cache_manager_v2=False)
    with pytest.raises(ValidationError):
        KvCacheConfig(remote_cache_config={
            "directory": str(tmp_path),
            "level": {
                "size": 1
            }
        },
                      disk_cache_size=1,
                      disk_cache_path=str(tmp_path))
    # A rebalance would claim donor chunks inside adjust(), which holds every request.
    with pytest.raises(ValidationError, match="enable_kv_pool_rebalance"):
        KvCacheConfig(remote_cache_config={
            "directory": str(tmp_path),
            "level": {
                "size": 1
            }
        },
                      enable_kv_pool_rebalance=True)
    assert KvCacheConfig(remote_cache_config={
        "directory": str(tmp_path),
        "donor": {
            "size": 1 << 30
        }
    },
                         enable_kv_pool_rebalance=True).enable_kv_pool_rebalance


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "remote_config",
    [
        # CTX style: a remote level and a donation.
        {
            "transport": {
                "kind": "fabric"
            },
            "donor": {
                "size": 8 << 30
            },
            "level": {
                "size": 200 << 30,
                "pool_ratio": [0.02, 0.98],
                "expected": {
                    "num_donors": 8,
                    "claim_size": 406 << 30
                },
            },
        },
        # GEN style: donation only.
        {
            "transport": {
                "kind": "fabric"
            },
            "donor": {
                "size": 160 << 30
            },
        },
    ],
    ids=["ctx", "gen"])
def test_remote_cache_config_survives_model_defaults(tmp_path, remote_config):
    # apply_model_defaults_to_llm_args rebuilds the args from a full dump, defaults included.
    remote_config = dict(remote_config, directory=str(tmp_path))
    llm_args = TorchLlmArgs(
        model=str(tmp_path),
        kv_cache_config=KvCacheConfig(remote_cache_config=remote_config))
    expected = llm_args.kv_cache_config.remote_cache_config
    apply_model_defaults_to_llm_args(
        llm_args, {"kv_cache_config": {
            "enable_block_reuse": False
        }})
    assert llm_args.kv_cache_config.enable_block_reuse is False
    assert llm_args.kv_cache_config.remote_cache_config == expected
    rebuilt = TorchLlmArgs(**llm_args.model_dump())
    assert rebuilt.kv_cache_config.remote_cache_config == expected


@pytest.mark.cpu_only
def test_KvCacheConfig_disk_offload_options(tmp_path):
    default = KvCacheConfig()
    assert default.disk_io_threads == 0
    assert default.disk_keep_copy_after_restore is False
    assert default.disk_write_through is False
    assert default.disk_protected_copy_fraction == 1.0

    config = KvCacheConfig(disk_cache_size=2048,
                           disk_cache_path=str(tmp_path),
                           disk_io_threads=16,
                           disk_keep_copy_after_restore=True,
                           disk_write_through=True)
    assert config.disk_io_threads == 16
    assert config.disk_keep_copy_after_restore is True
    assert config.disk_write_through is True

    disk = {"disk_cache_size": 2048, "disk_cache_path": str(tmp_path)}
    # Write-through does not need keep-copy, only the I/O pool.
    config = KvCacheConfig(**disk, disk_io_threads=4, disk_write_through=True)
    assert config.disk_write_through is True
    assert config.disk_keep_copy_after_restore is False

    with pytest.raises(ValidationError,
                       match="disk_write_through requires disk_io_threads"):
        KvCacheConfig(**disk, disk_write_through=True)

    # The options do nothing without a disk tier or with KV cache manager v1.
    with pytest.raises(ValidationError,
                       match="disk_io_threads requires disk_cache_size"):
        KvCacheConfig(disk_io_threads=4)
    with pytest.raises(
            ValidationError,
            match="disk_keep_copy_after_restore requires disk_cache_size"):
        KvCacheConfig(disk_keep_copy_after_restore=True)
    with pytest.raises(ValidationError,
                       match="requires use_kv_cache_manager_v2"):
        KvCacheConfig(**disk, disk_io_threads=4, use_kv_cache_manager_v2=False)
    with pytest.raises(ValidationError):
        KvCacheConfig(**disk, disk_io_threads=257)
    KvCacheConfig(**disk, disk_io_threads=256)
    # Without block reuse they only warn: there is nothing for them to act on.
    KvCacheConfig(**disk,
                  disk_keep_copy_after_restore=True,
                  enable_block_reuse=False)

    with pytest.raises(ValidationError):
        KvCacheConfig(disk_io_threads=-1)

    config = KvCacheConfig(**disk,
                           disk_io_threads=4,
                           disk_write_through=True,
                           disk_protected_copy_fraction=0.25)
    assert config.disk_protected_copy_fraction == 0.25
    for fraction in (-0.1, 1.5):
        with pytest.raises(ValidationError):
            KvCacheConfig(**disk, disk_protected_copy_fraction=fraction)
    with pytest.raises(
            ValidationError,
            match="disk_protected_copy_fraction requires disk_cache_size"):
        KvCacheConfig(disk_protected_copy_fraction=0.5)

    assert default.disk_write_behind_mib == 0
    config = KvCacheConfig(**disk,
                           disk_io_threads=4,
                           host_cache_size=0,
                           disk_write_behind_mib=64)
    assert config.disk_write_behind_mib == 64
    KvCacheConfig(**disk,
                  disk_io_threads=4,
                  host_cache_size=1 << 20,
                  disk_write_behind_mib=1 << 20)
    with pytest.raises(ValidationError):
        KvCacheConfig(**disk,
                      disk_io_threads=4,
                      host_cache_size=0,
                      disk_write_behind_mib=-1)
    with pytest.raises(ValidationError):
        KvCacheConfig(**disk,
                      disk_io_threads=4,
                      host_cache_size=0,
                      disk_write_behind_mib=(1 << 20) + 1)
    with pytest.raises(ValidationError):
        KvCacheConfig(**disk,
                      disk_io_threads=4,
                      host_cache_size=0,
                      disk_write_behind_mib=True)
    with pytest.raises(ValidationError,
                       match="disk_write_behind_mib requires disk_io_threads"):
        KvCacheConfig(**disk, host_cache_size=0, disk_write_behind_mib=64)
    with pytest.raises(ValidationError,
                       match="disk_write_behind_mib requires an explicit"):
        KvCacheConfig(**disk, disk_io_threads=4, disk_write_behind_mib=64)
    with pytest.raises(ValidationError,
                       match="disk_write_behind_mib requires disk_cache_size"):
        KvCacheConfig(disk_io_threads=4,
                      host_cache_size=0,
                      disk_write_behind_mib=64)
    with pytest.raises(ValidationError,
                       match="requires use_kv_cache_manager_v2"):
        KvCacheConfig(**disk,
                      disk_io_threads=4,
                      host_cache_size=0,
                      disk_write_behind_mib=64,
                      use_kv_cache_manager_v2=False)
    # Without retained copies it only warns: there is nothing for it to limit.
    KvCacheConfig(**disk, disk_protected_copy_fraction=0.5)

    from tensorrt_llm.runtime.kv_cache_manager_v2 import DiskCacheTierConfig

    tier = DiskCacheTierConfig(2048, str(tmp_path))
    assert tier.num_io_threads == 0
    assert tier.keep_copy_after_restore is False
    assert tier.write_through is False
    assert tier.protected_copy_fraction == 1.0
    tier.validate()

    tier = DiskCacheTierConfig(2048,
                               str(tmp_path),
                               num_io_threads=16,
                               keep_copy_after_restore=True,
                               write_through=True)
    tier.validate()
    assert tier.num_io_threads == 16

    DiskCacheTierConfig(2048,
                        str(tmp_path),
                        num_io_threads=4,
                        write_through=True).validate()
    with pytest.raises(ValueError, match="writeThrough requires numIoThreads"):
        DiskCacheTierConfig(2048, str(tmp_path), write_through=True).validate()
    with pytest.raises(ValueError,
                       match="numIoThreads must be between 0 and 256"):
        DiskCacheTierConfig(2048, str(tmp_path), num_io_threads=-1).validate()
    with pytest.raises(ValueError,
                       match="numIoThreads must be between 0 and 256"):
        DiskCacheTierConfig(2048, str(tmp_path), num_io_threads=257).validate()
    DiskCacheTierConfig(2048, str(tmp_path),
                        protected_copy_fraction=0.0).validate()
    for fraction in (-0.5, 1.5, float("nan")):
        with pytest.raises(
                ValueError,
                match="protectedCopyFraction must be between 0 and 1"):
            DiskCacheTierConfig(2048,
                                str(tmp_path),
                                protected_copy_fraction=fraction).validate()
    DiskCacheTierConfig(2048, str(tmp_path), num_io_threads=256).validate()
    assert tier.write_behind_bytes == 0
    wb_tier = DiskCacheTierConfig(2048,
                                  str(tmp_path),
                                  num_io_threads=4,
                                  write_behind_bytes=64 << 20)
    wb_tier.validate()
    assert wb_tier.write_behind_bytes == 64 << 20
    with pytest.raises(ValueError,
                       match="writeBehindBytes requires numIoThreads"):
        DiskCacheTierConfig(2048, str(tmp_path),
                            write_behind_bytes=64 << 20).validate()


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("write_behind_bytes", "num_io_threads", "error_match"),
    [
        pytest.param(
            -1, 4, "writeBehindBytes must be between 0 and", id="negative"),
        pytest.param(0, 0, None, id="zero"),
        pytest.param(1 << 40, 4, None, id="max_bound"),
        pytest.param(1 << 40,
                     0,
                     "writeBehindBytes requires numIoThreads",
                     id="max_bound_zero_threads"),
        pytest.param((1 << 40) + 1,
                     4,
                     "writeBehindBytes must be between 0 and",
                     id="above_max"),
    ],
)
def test_KvCacheConfig_disk_offload_options_write_behind_bounds(
        tmp_path, write_behind_bytes, num_io_threads, error_match):
    from tensorrt_llm.runtime.kv_cache_manager_v2 import DiskCacheTierConfig

    tier = DiskCacheTierConfig(2048,
                               str(tmp_path),
                               num_io_threads=num_io_threads,
                               write_behind_bytes=write_behind_bytes)
    assert tier.write_behind_bytes == write_behind_bytes
    if error_match is None:
        tier.validate()
    else:
        with pytest.raises(ValueError, match=error_match):
            tier.validate()

    if write_behind_bytes == -1:
        mutated = DiskCacheTierConfig(2048, str(tmp_path), num_io_threads=4)
        mutated.write_behind_bytes = -1
        assert mutated.write_behind_bytes == -1
        with pytest.raises(ValueError, match=error_match):
            mutated.validate()


@pytest.mark.cpu_only
class TestMultimodalEncoderCudaGraphConfig:

    def test_automatic_buckets_need_only_max_batch_size(self):
        config = MultimodalEncoderCudaGraphConfig(max_batch_size=8)
        assert config.max_batch_size == 8
        assert config.max_num_tokens is None
        assert config.buckets is None

    def test_automatic_buckets_accept_token_cap(self):
        config = MultimodalEncoderCudaGraphConfig(max_batch_size=8,
                                                  max_num_tokens=1024)
        assert config.max_num_tokens == 1024

    @pytest.mark.parametrize("kwargs", [
        {
            "max_batch_size": 0
        },
        {
            "max_batch_size": -1
        },
        {
            "max_batch_size": 8,
            "max_num_tokens": 0
        },
        {
            "max_num_tokens": 1024
        },
        {
            "buckets": [(256, 1)],
            "max_batch_size": 8
        },
        {
            "buckets": [(256, 1)],
            "max_num_tokens": 1024
        },
    ])
    def test_rejects_invalid_automatic_config(self, kwargs):
        with pytest.raises(ValidationError):
            MultimodalEncoderCudaGraphConfig(**kwargs)

    def test_both_modalities_accept_automatic_config(self):
        config = MultimodalConfig(
            encoder_cuda_graph={
                "vision": {
                    "max_batch_size": 8
                },
                "audio": {
                    "max_batch_size": 4,
                    "max_num_tokens": 2048
                },
            })
        assert config.encoder_cuda_graph["vision"].max_batch_size == 8
        assert config.encoder_cuda_graph["audio"].max_num_tokens == 2048

    def test_minimal_required_fields(self):
        config = MultimodalEncoderCudaGraphConfig(buckets=[(1035, 1)])
        assert config.buckets == [(1035, 1)]
        assert config.enable_padding is True
        assert config.warmup_steps == 2
        assert config.enable_replay_stats is False

        config = MultimodalEncoderCudaGraphConfig(buckets=[(1035, 1)],
                                                  enable_replay_stats=True)
        assert config.enable_replay_stats is True

    def test_explicit_buckets_deduped_and_sorted(self):
        config = MultimodalEncoderCudaGraphConfig(buckets=[(2069,
                                                            2), (1035,
                                                                 1), (2069, 2)])
        assert config.buckets == [(1035, 1), (2069, 2)]

    def test_explicit_buckets_accept_yaml_style_lists(self):
        config = MultimodalEncoderCudaGraphConfig(
            buckets=[[2069, 2], [1035, 1]])
        assert config.buckets == [(1035, 1), (2069, 2)]

    @pytest.mark.parametrize("kwargs", [{
        "buckets": []
    }, {}],
                             ids=["empty", "missing"])
    def test_rejects_absent_buckets(self, kwargs):
        with pytest.raises(ValidationError):
            MultimodalEncoderCudaGraphConfig(**kwargs)

    @pytest.mark.parametrize("buckets", [[(0, 1)], [(1, -2)], [(3, 0)]])
    def test_rejects_non_positive_buckets(self, buckets):
        with pytest.raises(ValidationError):
            MultimodalEncoderCudaGraphConfig(buckets=buckets)

    def test_rejects_buckets_with_too_few_tokens(self):
        with pytest.raises(ValidationError):
            MultimodalEncoderCudaGraphConfig(buckets=[(1, 2)])


@pytest.mark.cpu_only
class TestMultimodalConfig:

    def test_default_encoder_cuda_graph_is_none(self):
        assert MultimodalConfig().vision_gpu_normalize is False
        assert MultimodalConfig().encoder_attention_backend is None
        assert MultimodalConfig().encoder_cuda_graph is None
        assert MultimodalConfig().encoder_data_parallel_size is None
        assert MultimodalConfig().encoder_side_stream_max_ahead == 0
        assert MultimodalConfig().encoder_cache_max_bytes == 128 * 1024**2
        assert MultimodalConfig().encoder_scheduling_policy == "DEFAULT"
        assert MultimodalConfig().video_pruning_rate is None

    def test_torch_llm_args_default_multimodal_config(self):
        args = TorchLlmArgs(model=llama_model_path)
        assert isinstance(args.multimodal_config, MultimodalConfig)
        assert args.multimodal_config.vision_gpu_normalize is False
        assert args.multimodal_config.encoder_attention_backend is None
        assert args.multimodal_config.encoder_cuda_graph is None
        assert args.multimodal_config.encoder_data_parallel_size is None
        assert args.multimodal_config.encoder_side_stream_max_ahead == 0
        assert args.multimodal_config.encoder_cache_max_bytes == 128 * 1024**2
        assert args.multimodal_config.encoder_scheduling_policy == "DEFAULT"
        assert args.multimodal_config.video_pruning_rate is None

    @pytest.mark.parametrize("enabled", [False, True])
    def test_vision_gpu_normalize_yaml(self, enabled: bool):
        config = yaml.safe_load(
            f"multimodal_config:\n  vision_gpu_normalize: {str(enabled).lower()}\n"
        )
        args = TorchLlmArgs(model=llama_model_path, **config)
        assert args.multimodal_config.vision_gpu_normalize is enabled
        dumped = args.multimodal_config.model_dump()
        assert dumped["vision_gpu_normalize"] is enabled

    @pytest.mark.parametrize("value", [None, "invalid", 2, [], {}])
    def test_vision_gpu_normalize_rejects_invalid_values(self, value):
        with pytest.raises(ValidationError):
            MultimodalConfig(vision_gpu_normalize=value)

    @staticmethod
    def _input_processor_kwargs_from_build(*,
                                           encoder_only: bool = False,
                                           vision_gpu_normalize: bool = False,
                                           mm_encoder_only: bool | None = None):
        from tensorrt_llm.llmapi.llm import BaseLLM

        cls = public_llmapi.MultimodalEncoder if encoder_only else TorchLLM
        llm = cls.__new__(cls)
        llm.shutdown = lambda: None
        args_kwargs = dict(
            multimodal_config=MultimodalConfig(
                vision_gpu_normalize=vision_gpu_normalize),
            trust_remote_code=True,
            enable_tokenization_cache=False,
            prompt_token_cache_config=None,
        )
        if mm_encoder_only is not None:
            args_kwargs["mm_encoder_only"] = mm_encoder_only
        llm.args = SimpleNamespace(**args_kwargs)
        llm._hf_model_dir = "unused"
        for method in ("_try_load_tokenizer", "_try_load_hf_model_config",
                       "_capture_usage_startup",
                       "_reject_token_encoder_config_without_buckets",
                       "_try_load_generation_config",
                       "_try_load_generation_config_explicit_values"):
            setattr(llm, method, lambda *args, **kwargs: None)
        module = "mm_encoder" if encoder_only else "llm"
        with (patch.object(BaseLLM, "_build_model")), (patch(
                "tensorrt_llm.llmapi.llm.check_quantization_compute_capability"
        )), (patch("tensorrt_llm.llmapi.llm.check_architecture_registered")
             ), patch(
                 f"tensorrt_llm.llmapi.{module}.create_input_processor",
                 side_effect=ValueError("input processor boundary")) as factory:
            with pytest.raises(ValueError, match="input processor boundary"):
                llm._build_model()
        return factory.call_args.kwargs

    @pytest.mark.parametrize("enabled", [False, True])
    @pytest.mark.parametrize("encoder_only", [False, True])
    def test_vision_gpu_normalize_reaches_input_processor(
            self, enabled: bool, encoder_only: bool):
        kwargs = self._input_processor_kwargs_from_build(
            encoder_only=encoder_only,
            vision_gpu_normalize=enabled,
        )
        assert kwargs.get("vision_gpu_normalize", False) is enabled
        assert ("vision_gpu_normalize" in kwargs) is enabled

    @pytest.mark.cpu_only
    @pytest.mark.parametrize(
        "mm_encoder_only",
        [True, False],
        ids=["torch_llm_mm_encoder_only", "torch_llm_full"],
    )
    def test_mm_encoder_only_reaches_input_processor(self,
                                                     mm_encoder_only: bool):
        kwargs = self._input_processor_kwargs_from_build(
            mm_encoder_only=mm_encoder_only, )
        assert kwargs.get("mm_encoder_only", False) is mm_encoder_only
        assert ("mm_encoder_only" in kwargs) is mm_encoder_only

    @pytest.mark.parametrize(
        "parallel_args,error_match",
        [
            ({
                "tensor_parallel_size": 2,
                "pipeline_parallel_size": 2
            }, "requires pipeline_parallel_size"),
            ({
                "tensor_parallel_size": 2,
                "context_parallel_size": 2
            }, "requires pipeline_parallel_size"),
            ({
                "tensor_parallel_size": 3
            }, "must divide tensor_parallel_size"),
            ({
                "tensor_parallel_size": 4,
                "orchestrator_type": "ray"
            }, "must be 1 or tensor_parallel_size"),
        ],
    )
    def test_encoder_dp_rejects_invalid_parallelism_at_startup(
            self, parallel_args, error_match):
        with pytest.raises(ValueError, match=error_match):
            TorchLlmArgs(
                model=llama_model_path,
                multimodal_config=MultimodalConfig(
                    encoder_data_parallel_size=2),
                **parallel_args,
            )

    @pytest.mark.parametrize("encoder_dp_size", [None, 1, 2, 4])
    @pytest.mark.parametrize("attention_dp", [False, True])
    def test_encoder_dp_accepts_valid_parallelism(self, encoder_dp_size,
                                                  attention_dp):
        args = TorchLlmArgs(
            model=llama_model_path,
            tensor_parallel_size=4,
            enable_attention_dp=attention_dp,
            multimodal_config=MultimodalConfig(
                encoder_data_parallel_size=encoder_dp_size),
        )
        assert args.multimodal_config.encoder_data_parallel_size == encoder_dp_size

    def test_encoder_dp_accepts_ray_with_one_replica_per_rank(self):
        args = TorchLlmArgs(
            model=llama_model_path,
            orchestrator_type="ray",
            tensor_parallel_size=2,
            multimodal_config=MultimodalConfig(encoder_data_parallel_size=2),
        )
        assert args.multimodal_config.encoder_data_parallel_size == 2

    def test_encoder_only_rejects_attention_dp_with_shared_encoder_tp(self):
        with pytest.raises(ValueError,
                           match="does not support mm_encoder_only"):
            TorchLlmArgs(
                model=llama_model_path,
                tensor_parallel_size=2,
                enable_attention_dp=True,
                mm_encoder_only=True,
                multimodal_config=MultimodalConfig(
                    encoder_data_parallel_size=1),
            )

    def test_disable_mm_encoder_disables_encoder_cache(self):
        multimodal_config = MultimodalConfig(encoder_cache_max_bytes="1MiB")
        args = TorchLlmArgs(
            model=llama_model_path,
            checkpoint_format="HF",
            disable_mm_encoder=True,
            multimodal_config=multimodal_config,
        )

        assert args.multimodal_config.encoder_cache_max_bytes == 0
        assert multimodal_config.encoder_cache_max_bytes == 1024**2

    @pytest.mark.parametrize("mm_encoder_only", [False, True],
                             ids=["prefill_worker", "encoder_worker"])
    def test_mm_disaggregation_env_disables_mm_encoder_off_encoder_worker(
            self, monkeypatch, mm_encoder_only):
        monkeypatch.setenv("TLLM_MULTIMODAL_DISAGGREGATED", "1")
        args = TorchLlmArgs(model=llama_model_path,
                            checkpoint_format="HF",
                            mm_encoder_only=mm_encoder_only)

        cache_bytes = args.multimodal_config.encoder_cache_max_bytes
        assert args.disable_mm_encoder is not mm_encoder_only
        assert (cache_bytes == 0) is not mm_encoder_only

    def test_multimodal_encoder_role_is_known_at_validation(self, monkeypatch):
        """MultimodalEncoder keeps its encoder under TLLM_MULTIMODAL_DISAGGREGATED=1."""
        monkeypatch.setenv("TLLM_MULTIMODAL_DISAGGREGATED", "1")

        class Built(Exception):
            pass

        def build_model(encoder):
            raise Built(encoder.args)

        monkeypatch.setattr(MultimodalEncoder, "_build_model", build_model)
        with pytest.raises(Built) as built:
            MultimodalEncoder(model=llama_model_path)
        args = built.value.args[0]
        assert args.mm_encoder_only and not args.disable_mm_encoder

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            (0, 0),
            ("0", 0),
            ("4KB", 4 * 1024),
            ("512MB", 512 * 1024**2),
            ("1GB", 1024**3),
            ("1GiB", 1024**3),
            ("2TB", 2 * 1024**4),
        ],
    )
    def test_encoder_cache_max_bytes_parses_binary_units(self, value, expected):
        config = MultimodalConfig(encoder_cache_max_bytes=value)
        assert config.encoder_cache_max_bytes == expected

    @pytest.mark.parametrize("value", ["-1", "1.5GB", "1XB", "GB", object()])
    def test_encoder_cache_max_bytes_rejects_invalid_values(self, value):
        with pytest.raises(ValidationError):
            MultimodalConfig(encoder_cache_max_bytes=value)

    def test_torch_llm_args_with_encoder_side_stream_max_ahead(self):
        args = TorchLlmArgs(model=llama_model_path,
                            multimodal_config=MultimodalConfig(
                                encoder_side_stream_max_ahead=2, ))
        assert args.multimodal_config.encoder_side_stream_max_ahead == 2
        assert args.multimodal_config.encoder_cache_max_bytes == 128 * 1024**2

    def test_torch_llm_args_with_eager_encoder_scheduling(self):
        args = TorchLlmArgs(model=llama_model_path,
                            multimodal_config=MultimodalConfig(
                                encoder_scheduling_policy="EAGER"))
        assert args.multimodal_config.encoder_scheduling_policy == "EAGER"

    def test_torch_llm_args_with_multimodal_video_pruning_rate(self):
        args = TorchLlmArgs(
            model=llama_model_path,
            multimodal_config=MultimodalConfig(video_pruning_rate=0.5))
        assert args.multimodal_config.video_pruning_rate == 0.5

    def test_torch_llm_args_with_encoder_cuda_graph_buckets(self):
        args = TorchLlmArgs(
            model=llama_model_path,
            multimodal_config=MultimodalConfig(
                encoder_cuda_graph={
                    "vision":
                    MultimodalEncoderCudaGraphConfig(buckets=[(1035,
                                                               1), (2069, 2)])
                }))
        encoder_graph = args.multimodal_config.encoder_cuda_graph
        assert encoder_graph["vision"].buckets == [(1035, 1), (2069, 2)]

    def test_torch_llm_args_with_encoder_cuda_graph_buckets_yaml(self):
        args = TorchLlmArgs(
            model=llama_model_path,
            multimodal_config={
                "encoder_cuda_graph": {
                    "vision": {
                        "buckets": [[2069, 2], [1035, 1]]
                    }
                }
            },
        )
        encoder_graph = args.multimodal_config.encoder_cuda_graph
        assert encoder_graph["vision"].buckets == [(1035, 1), (2069, 2)]

    def test_torch_llm_args_with_encoder_side_stream_max_ahead_yaml(self):
        args = TorchLlmArgs(
            model=llama_model_path,
            multimodal_config={
                "encoder_side_stream_max_ahead": 2,
                "encoder_cache_max_bytes": 0,
                "encoder_scheduling_policy": "EAGER",
                "video_pruning_rate": 0.5,
            },
        )
        assert args.multimodal_config.encoder_side_stream_max_ahead == 2
        assert args.multimodal_config.encoder_scheduling_policy == "EAGER"
        assert args.multimodal_config.video_pruning_rate == 0.5

    def test_encoder_cuda_graph_and_side_stream_max_ahead_are_exclusive(self):
        with pytest.raises(ValidationError, match="mutually exclusive"):
            TorchLlmArgs(
                model=llama_model_path,
                multimodal_config={
                    "encoder_cuda_graph": {
                        "vision": {
                            "buckets": [[1035, 1]]
                        }
                    },
                    "encoder_side_stream_max_ahead": 1,
                    "encoder_cache_max_bytes": 0,
                },
            )

    def test_encoder_cache_and_side_stream_max_ahead_can_be_combined(self):
        config = MultimodalConfig(
            encoder_cache_max_bytes="1MiB",
            encoder_side_stream_max_ahead=1,
        )

        assert config.encoder_cache_max_bytes == 1024**2
        assert config.encoder_side_stream_max_ahead == 1


@pytest.mark.parametrize("kwargs", [
    {
        "pool_ratio": []
    },
    {
        "pool_ratio": [0.0, 1.0]
    },
    {
        "pool_ratio": [0.25, 0.25]
    },
    {
        "avg_seq_len": 0
    },
])
@pytest.mark.cpu_only
def test_KvCacheConfig_pool_ratio_avg_seq_len_validation(kwargs):
    with pytest.raises(ValidationError):
        KvCacheConfig(**kwargs)


@pytest.mark.cpu_only
def test_CapacitySchedulerPolicy():
    val = CapacitySchedulerPolicy.MAX_UTILIZATION
    assert PybindMirror.maybe_to_pybind(
        val) == tle.CapacitySchedulerPolicy.MAX_UTILIZATION


@pytest.mark.cpu_only
def test_ContextChunkingPolicy():
    val = ContextChunkingPolicy.EQUAL_PROGRESS
    assert PybindMirror.maybe_to_pybind(
        val) == tle.ContextChunkingPolicy.EQUAL_PROGRESS


@pytest.mark.cpu_only
def test_SleepConfig_restore_modes_normalized_from_dict():
    sleep_config = SleepConfig(
        restore_modes={
            ExecutorMemoryType.KV_CACHE.value: "NONE",
            ExecutorMemoryType.MODEL_WEIGHTS_MAIN.value: "CPU",
        })

    assert sleep_config.restore_modes[
        ExecutorMemoryType.KV_CACHE] == RestoreMode.NONE
    assert sleep_config.restore_modes[
        ExecutorMemoryType.MODEL_WEIGHTS_MAIN] == RestoreMode.CPU
    assert isinstance(sleep_config.restore_modes[ExecutorMemoryType.SAMPLER],
                      RestoreMode)


@pytest.mark.cpu_only
def test_SleepConfig_restore_modes_normalized_from_defaultdict():
    sleep_config = SleepConfig(restore_modes=defaultdict(
        lambda: RestoreMode.CPU, {
            ExecutorMemoryType.KV_CACHE: RestoreMode.NONE,
            ExecutorMemoryType.MODEL_WEIGHTS_MAIN: "PINNED",
        }))

    assert sleep_config.restore_modes[
        ExecutorMemoryType.KV_CACHE] == RestoreMode.NONE
    assert sleep_config.restore_modes[
        ExecutorMemoryType.MODEL_WEIGHTS_MAIN] == RestoreMode.PINNED
    assert sleep_config.restore_modes[
        ExecutorMemoryType.SAMPLER] == RestoreMode.CPU


@pytest.mark.cpu_only
def test_SleepConfig_is_picklable():
    """SleepConfig with default construction must survive a pickle round-trip.

    MPI worker initialisation serialises llm_args (including SleepConfig) via
    pickle to distribute configuration to each rank.  The defaultdict inside
    restore_modes previously used a closure lambda as its default_factory, which
    is not picklable.  This test catches any regression to that pattern.
    """
    import pickle

    cfg_default = SleepConfig()
    rt = pickle.loads(pickle.dumps(cfg_default))  # noqa: S301
    assert rt.restore_modes == cfg_default.restore_modes


@pytest.mark.cpu_only
def test_SleepConfig_pickle_custom_restore_modes_roundtrip():
    """SleepConfig with explicit per-key overrides must survive a pickle round-trip."""
    import pickle

    cfg_custom = SleepConfig(
        restore_modes={
            ExecutorMemoryType.KV_CACHE.value: "NONE",
            ExecutorMemoryType.MODEL_WEIGHTS_MAIN.value: "CPU",
        })
    rt_custom = pickle.loads(pickle.dumps(cfg_custom))  # noqa: S301
    assert rt_custom.restore_modes[
        ExecutorMemoryType.KV_CACHE] == RestoreMode.NONE
    assert rt_custom.restore_modes[
        ExecutorMemoryType.MODEL_WEIGHTS_MAIN] == RestoreMode.CPU


@pytest.mark.cpu_only
def test_SleepConfig_pickle_defaultfactory_survives_roundtrip():
    """The defaultdict default_factory must remain functional after pickle.

    Missing keys should return a valid RestoreMode rather than raising
    KeyError, proving the factory (not just the already-present entries)
    was serialised correctly.
    """
    import pickle

    cfg_default = SleepConfig()
    rt = pickle.loads(pickle.dumps(cfg_default))  # noqa: S301

    missing_key = ExecutorMemoryType.SAMPLER
    assert isinstance(rt.restore_modes[missing_key], RestoreMode)
    assert rt.restore_modes[missing_key] == cfg_default.restore_modes[
        missing_key]


@pytest.mark.cpu_only
def test_DynamicBatchConfig_declaration():
    config = DynamicBatchConfig(enable_batch_size_tuning=True,
                                enable_max_num_tokens_tuning=True,
                                dynamic_batch_moving_average_window=10)

    pybind_config = PybindMirror.maybe_to_pybind(config)

    assert pybind_config.enable_batch_size_tuning == True
    assert pybind_config.enable_max_num_tokens_tuning == True
    assert pybind_config.dynamic_batch_moving_average_window == 10


@pytest.mark.cpu_only
def test_SchedulerConfig_declaration() -> None:
    default_config = SchedulerConfig()
    default_pybind_config = PybindMirror.maybe_to_pybind(default_config)
    assert default_config.enable_prefix_aware_scheduling is True
    assert default_pybind_config.enable_prefix_aware_scheduling is True
    config = SchedulerConfig(
        capacity_scheduler_policy=CapacitySchedulerPolicy.MAX_UTILIZATION,
        context_chunking_policy=ContextChunkingPolicy.EQUAL_PROGRESS,
        dynamic_batch_config=DynamicBatchConfig(
            enable_batch_size_tuning=True,
            enable_max_num_tokens_tuning=True,
            dynamic_batch_moving_average_window=10),
        enable_prefix_aware_scheduling=False)

    pybind_config = PybindMirror.maybe_to_pybind(config)
    assert pybind_config.capacity_scheduler_policy == tle.CapacitySchedulerPolicy.MAX_UTILIZATION
    assert pybind_config.context_chunking_policy == tle.ContextChunkingPolicy.EQUAL_PROGRESS
    assert PybindMirror.pybind_equals(pybind_config.dynamic_batch_config,
                                      config.dynamic_batch_config._to_pybind())
    assert pybind_config.enable_prefix_aware_scheduling is False


@pytest.mark.cpu_only
def test_gen_preemption_config() -> None:
    assert not SchedulerConfig().gen_preemption.enabled
    merged = update_llm_args_with_extra_dict({"model": "dummy"},
                                             yaml.safe_load("""
scheduler_config:
  gen_preemption:
    target_output_tps: 32.5
"""))
    config = SchedulerConfig(**merged["scheduler_config"]).gen_preemption
    assert config.target_output_tps == 32.5 and config.enabled
    assert SchedulerConfig(gen_preemption={
        "tpot_budget": 0.1
    }).gen_preemption.enabled
    for bad in ({
            "target_output_tps": 0
    }, {
            "tpot_budget": 1.0
    }, {
            "tpot_budget": 0.1,
            "target_output_tps": 40
    }, {
            "policy": "wait"
    }):
        with pytest.raises(ValidationError):
            llm_args_mod.GenPreemptionConfig(**bad)


@pytest.mark.cpu_only
@pytest.mark.parametrize("parallel", [{
    "pipeline_parallel_size": 2
}, {
    "tensor_parallel_size": 2,
    "enable_attention_dp": True
}])
def test_gen_preemption_rejects_pp_and_attention_dp(parallel) -> None:
    on = SchedulerConfig(gen_preemption={"target_output_tps": 40})
    with pytest.raises(ValueError, match="does not support"):
        TorchLlmArgs(model=llama_model_path, scheduler_config=on, **parallel)
    TorchLlmArgs(model=llama_model_path, **parallel)  # off: no restriction


@pytest.mark.cpu_only
@pytest.mark.parametrize("loop", [{
    "pipeline_parallel_size": 2
}, {
    "disable_overlap_scheduler": True
}])
def test_defer_generation_only_release_needs_the_overlap_loop(loop) -> None:
    """Rejected at parse time, before any rank loads the checkpoint."""
    defer = KvCacheConfig(defer_generation_only_release=True)
    with pytest.raises(ValueError, match="overlap scheduler loop"):
        TorchLlmArgs(model=llama_model_path, kv_cache_config=defer, **loop)
    TorchLlmArgs(model=llama_model_path, kv_cache_config=defer)


@pytest.mark.cpu_only
def test_PeftCacheConfig_declaration():
    config = PeftCacheConfig(num_host_module_layer=1,
                             num_device_module_layer=1,
                             optimal_adapter_size=64,
                             max_adapter_size=128,
                             num_put_workers=1,
                             num_ensure_workers=1,
                             num_copy_streams=1,
                             max_pages_per_block_host=24,
                             max_pages_per_block_device=8,
                             device_cache_percent=0.5,
                             host_cache_size=1024,
                             lora_prefetch_dir=".")

    pybind_config = PybindMirror.maybe_to_pybind(config)
    assert pybind_config.num_host_module_layer == 1
    assert pybind_config.num_device_module_layer == 1
    assert pybind_config.optimal_adapter_size == 64
    assert pybind_config.max_adapter_size == 128
    assert pybind_config.num_put_workers == 1
    assert pybind_config.num_ensure_workers == 1
    assert pybind_config.num_copy_streams == 1
    assert pybind_config.max_pages_per_block_host == 24
    assert pybind_config.max_pages_per_block_device == 8
    assert pybind_config.device_cache_percent == 0.5
    assert pybind_config.host_cache_size == 1024
    assert pybind_config.lora_prefetch_dir == "."


@pytest.mark.cpu_only
def test_PeftCacheConfig_from_pybind():
    pybind_config = tle.PeftCacheConfig(num_host_module_layer=1,
                                        num_device_module_layer=1,
                                        optimal_adapter_size=64,
                                        max_adapter_size=128,
                                        num_put_workers=1,
                                        num_ensure_workers=1,
                                        num_copy_streams=1,
                                        max_pages_per_block_host=24,
                                        max_pages_per_block_device=8,
                                        device_cache_percent=0.5,
                                        host_cache_size=1024,
                                        lora_prefetch_dir=".")

    config = PeftCacheConfig.from_pybind(pybind_config)
    assert config.num_host_module_layer == 1
    assert config.num_device_module_layer == 1
    assert config.optimal_adapter_size == 64
    assert config.max_adapter_size == 128
    assert config.num_put_workers == 1
    assert config.num_ensure_workers == 1
    assert config.num_copy_streams == 1
    assert config.max_pages_per_block_host == 24
    assert config.max_pages_per_block_device == 8
    assert config.device_cache_percent == 0.5
    assert config.host_cache_size == 1024
    assert config.lora_prefetch_dir == "."


@pytest.mark.cpu_only
def test_PeftCacheConfig_from_pybind_gets_python_only_default_values_when_none(
):
    pybind_config = tle.PeftCacheConfig(num_host_module_layer=1,
                                        num_device_module_layer=1,
                                        optimal_adapter_size=64,
                                        max_adapter_size=128,
                                        num_put_workers=1,
                                        num_ensure_workers=1,
                                        num_copy_streams=1,
                                        max_pages_per_block_host=24,
                                        max_pages_per_block_device=8,
                                        device_cache_percent=None,
                                        host_cache_size=None,
                                        lora_prefetch_dir=".")

    config = PeftCacheConfig.from_pybind(pybind_config)
    assert config.num_host_module_layer == 1
    assert config.num_device_module_layer == 1
    assert config.optimal_adapter_size == 64
    assert config.max_adapter_size == 128
    assert config.num_put_workers == 1
    assert config.num_ensure_workers == 1
    assert config.num_copy_streams == 1
    assert config.max_pages_per_block_host == 24
    assert config.max_pages_per_block_device == 8
    assert config.device_cache_percent == PeftCacheConfig.model_fields[
        "device_cache_percent"].default
    assert config.host_cache_size == PeftCacheConfig.model_fields[
        "host_cache_size"].default
    assert config.lora_prefetch_dir == "."


@pytest.mark.cpu_only
class TestTelemetryConfigPrecedence:
    """Telemetry-config precedence in the merge helper.

    Two modes are exercised:
    - `explicit_cli_keys is None` (legacy / programmatic): YAML wins on
      conflicts; `usage_context` carve-out still applies.
    - `explicit_cli_keys` provided (CLI mode): explicit keys win on
      conflicts; see `TestExplicitCliKeysPrecedence` for that path.
    """

    def test_default_telemetry_config_preserved_when_no_yaml(self):
        """Default telemetry_config survives YAML merge when YAML has none."""
        from tensorrt_llm.usage.config import TelemetryConfig, UsageContext
        base = {
            "model":
            "dummy",
            "telemetry_config":
            TelemetryConfig(disabled=False,
                            usage_context=UsageContext.CLI_SERVE),
        }
        yaml_dict = {"max_batch_size": 8}
        merged = update_llm_args_with_extra_dict(base, yaml_dict)
        tc = merged["telemetry_config"]
        assert isinstance(tc, TelemetryConfig)
        assert tc.disabled is False
        assert tc.usage_context == UsageContext.CLI_SERVE

    def test_yaml_can_override_disabled(self):
        """YAML telemetry_config.disabled overrides the default."""
        from tensorrt_llm.usage.config import TelemetryConfig, UsageContext
        base = {
            "model":
            "dummy",
            "telemetry_config":
            TelemetryConfig(disabled=False,
                            usage_context=UsageContext.CLI_SERVE),
        }
        yaml_dict = {"telemetry_config": {"disabled": True}}
        merged = update_llm_args_with_extra_dict(base, yaml_dict)
        tc = merged["telemetry_config"]
        assert isinstance(tc, TelemetryConfig)
        assert tc.disabled is True

    def test_yaml_cannot_override_usage_context(self):
        """usage_context is coupled to the CLI entry point.

        The CLI entry point (serve, eval, etc.) that first creates the
        TelemetryConfig sets usage_context, so YAML must not override it.
        """
        from tensorrt_llm.usage.config import TelemetryConfig, UsageContext
        base = {
            "model":
            "dummy",
            "telemetry_config":
            TelemetryConfig(disabled=False,
                            usage_context=UsageContext.CLI_SERVE),
        }
        yaml_dict = {
            "telemetry_config": {
                "disabled": True,
                "usage_context": "cli_eval",
            }
        }
        merged = update_llm_args_with_extra_dict(base, yaml_dict)
        tc = merged["telemetry_config"]
        assert isinstance(tc, TelemetryConfig)
        assert tc.usage_context == UsageContext.CLI_SERVE
        assert tc.disabled is True

    def test_cli_disabled_overrides_yaml_enabled_legacy_fixup(self):
        """Legacy post-merge fixup pattern (preserved for back-compat).

        This exercises the pre-`explicit_cli_keys` flow where the CLI entry
        point overrode `disabled` after the merge by hand. The CLI tools no
        longer use this pattern (they pass `explicit_cli_keys={"telemetry"}`
        instead — see `TestExplicitCliKeysPrecedence`), but third-party
        callers may still build the merge this way.
        """
        from tensorrt_llm.usage.config import TelemetryConfig, UsageContext
        base = {
            "model":
            "dummy",
            "telemetry_config":
            TelemetryConfig(disabled=False,
                            usage_context=UsageContext.CLI_EVAL),
        }
        yaml_dict = {"telemetry_config": {"disabled": False}}
        merged = update_llm_args_with_extra_dict(base, yaml_dict)
        telemetry = False
        if not telemetry:
            merged["telemetry_config"] = merged["telemetry_config"].model_copy(
                update={"disabled": True})
        tc = merged["telemetry_config"]
        assert tc.disabled is True
        assert tc.usage_context == UsageContext.CLI_EVAL

    def test_yaml_disabled_respected_when_cli_not_set(self):
        """YAML disabled=true is honored when explicit_cli_keys is None."""
        from tensorrt_llm.usage.config import TelemetryConfig, UsageContext
        base = {
            "model":
            "dummy",
            "telemetry_config":
            TelemetryConfig(disabled=False,
                            usage_context=UsageContext.CLI_SERVE),
        }
        yaml_dict = {"telemetry_config": {"disabled": True}}
        merged = update_llm_args_with_extra_dict(base, yaml_dict)
        tc = merged["telemetry_config"]
        assert tc.disabled is True
        assert tc.usage_context == UsageContext.CLI_SERVE

    @pytest.mark.parametrize("yaml_value", [None, False, "invalid", 0])
    def test_yaml_null_telemetry_config_preserves_default(self, yaml_value):
        """YAML telemetry_config: null/false/invalid preserves the CLI default."""
        from tensorrt_llm.usage.config import TelemetryConfig, UsageContext
        base = {
            "model":
            "dummy",
            "telemetry_config":
            TelemetryConfig(disabled=False,
                            usage_context=UsageContext.CLI_SERVE),
        }
        yaml_dict = {"telemetry_config": yaml_value}
        merged = update_llm_args_with_extra_dict(base, yaml_dict)
        tc = merged["telemetry_config"]
        assert isinstance(tc, TelemetryConfig)
        assert tc.usage_context == UsageContext.CLI_SERVE
        assert tc.disabled is False


@pytest.mark.cpu_only
class TestExplicitCliKeysPrecedence:
    """`explicit_cli_keys` makes the CLI side win over YAML on conflicts."""

    def test_explicit_cli_key_wins_over_yaml_scalar(self):
        base = {"model": "dummy", "tensor_parallel_size": 4}
        yaml_dict = {"tensor_parallel_size": 8}
        merged = update_llm_args_with_extra_dict(
            base, yaml_dict, explicit_cli_keys={"tensor_parallel_size"})
        assert merged["tensor_parallel_size"] == 4

    def test_non_explicit_value_loses_to_yaml_scalar(self):
        # Backward-compat: when explicit_cli_keys is None, today's "YAML wins"
        # behavior is preserved.
        base = {"model": "dummy", "tensor_parallel_size": 4}
        yaml_dict = {"tensor_parallel_size": 8}
        merged = update_llm_args_with_extra_dict(base, yaml_dict)
        assert merged["tensor_parallel_size"] == 8

    def test_kv_cache_config_explicit_field_wins_yaml_siblings_preserved(self):
        # CLI builds a KvCacheConfig from --free_gpu_memory_fraction; YAML
        # provides a partial kv_cache_config with sibling fields that should
        # survive the merge.
        base = {
            "model": "dummy",
            "kv_cache_config": KvCacheConfig(free_gpu_memory_fraction=0.85),
        }
        yaml_dict = {
            "kv_cache_config": {
                "free_gpu_memory_fraction": 0.5,
                "enable_block_reuse": False,
            }
        }
        merged = update_llm_args_with_extra_dict(
            base, yaml_dict, explicit_cli_keys={"free_gpu_memory_fraction"})
        kv = merged["kv_cache_config"]
        assert kv.free_gpu_memory_fraction == 0.85
        assert kv.enable_block_reuse is False

    def test_multimodal_config_yaml_siblings_preserved(self):
        base = {
            "model":
            "dummy",
            "multimodal_config":
            MultimodalConfig(
                encoder_side_stream_max_ahead=2,
                encoder_cache_max_bytes=0,
            ),
        }
        yaml_dict = {
            "multimodal_config": {
                "video_pruning_rate": 0.5,
            }
        }
        merged = update_llm_args_with_extra_dict(base, yaml_dict)
        multimodal_config = merged["multimodal_config"]
        assert multimodal_config.encoder_side_stream_max_ahead == 2
        assert multimodal_config.video_pruning_rate == 0.5

    def test_multimodal_config_null_yaml_preserves_base_config(self):
        base = {
            "model":
            "dummy",
            "multimodal_config":
            MultimodalConfig(
                encoder_side_stream_max_ahead=2,
                encoder_cache_max_bytes=0,
            ),
        }
        yaml_dict = {"multimodal_config": None}
        merged = update_llm_args_with_extra_dict(base, yaml_dict)
        multimodal_config = merged["multimodal_config"]
        assert multimodal_config.encoder_side_stream_max_ahead == 2

    def test_telemetry_explicit_disabled_wins_over_yaml(self):
        from tensorrt_llm.usage.config import TelemetryConfig, UsageContext
        base = {
            "model":
            "dummy",
            "telemetry_config":
            TelemetryConfig(disabled=True,
                            usage_context=UsageContext.CLI_SERVE),
        }
        yaml_dict = {"telemetry_config": {"disabled": False}}
        merged = update_llm_args_with_extra_dict(
            base, yaml_dict, explicit_cli_keys={"telemetry"})
        assert merged["telemetry_config"].disabled is True

    def test_kv_cache_dtype_explicit_wins_over_yaml(self):
        # Mirrors the kv_cache_config tier-2 path for the second mapped CLI
        # scalar (`--kv_cache_dtype` -> `kv_cache_config.dtype`).
        base = {
            "model": "dummy",
            "kv_cache_config": KvCacheConfig(dtype="fp8"),
        }
        yaml_dict = {"kv_cache_config": {"dtype": "auto"}}
        merged = update_llm_args_with_extra_dict(
            base, yaml_dict, explicit_cli_keys={"kv_cache_dtype"})
        assert merged["kv_cache_config"].dtype == "fp8"

    def test_enable_block_reuse_explicit_wins_over_yaml(self):
        # Mirrors the kv_cache_config tier-2 path for `--disable_kv_cache_reuse`,
        # which translates to `enable_block_reuse` in explicit_cli_keys.
        base = {
            "model": "dummy",
            "kv_cache_config": KvCacheConfig(enable_block_reuse=False),
        }
        yaml_dict = {"kv_cache_config": {"enable_block_reuse": True}}
        merged = update_llm_args_with_extra_dict(
            base, yaml_dict, explicit_cli_keys={"enable_block_reuse"})
        assert merged["kv_cache_config"].enable_block_reuse is False


@pytest.mark.cpu_only
class TestEvalTranslationMap:
    """eval's _CLICK_TO_LLM_ARG via the shared helper."""

    def _collect(self, click_param_names):
        """Simulate a Click ctx with the given params explicitly set."""
        import click as _click

        from tensorrt_llm.commands import eval as eval_mod
        from tensorrt_llm.commands.utils import collect_explicit_cli_keys

        class _FakeCtx:
            params = {name: object() for name in click_param_names}

            @staticmethod
            def get_parameter_source(name):
                from click.core import ParameterSource
                return ParameterSource.COMMANDLINE

        original = _click.get_current_context
        _click.get_current_context = lambda: _FakeCtx
        try:
            return collect_explicit_cli_keys(
                exclude=("extra_llm_api_options", "config"),
                translate=eval_mod._CLICK_TO_LLM_ARG)
        finally:
            _click.get_current_context = original

    @pytest.mark.parametrize(
        "click_name,expected",
        [
            ("tp_size", "tensor_parallel_size"),
            ("pp_size", "pipeline_parallel_size"),
            ("ep_size", "moe_expert_parallel_size"),
            ("kv_cache_free_gpu_memory_fraction", "free_gpu_memory_fraction"),
            ("disable_kv_cache_reuse", "enable_block_reuse"),
            ("max_batch_size", "max_batch_size"),  # unmapped: identity
        ])
    def test_translation(self, click_name, expected):
        assert expected in self._collect({click_name})

    def test_meta_flags_excluded(self):
        assert self._collect({"extra_llm_api_options", "config"}) == set()


@pytest.mark.cpu_only
class TestBenchTranslationMap:
    """`collect_explicit_cli_keys` in bench.benchmark rewrites Click param names."""

    def _collect(self, click_param_names):
        import click as _click

        from tensorrt_llm.bench import benchmark as bench_mod

        class _FakeCtx:
            params = {name: object() for name in click_param_names}

            @staticmethod
            def get_parameter_source(name):
                from click.core import ParameterSource
                return ParameterSource.COMMANDLINE

        # `bench_mod.collect_explicit_cli_keys()` calls `click.get_current_context()`.
        original = _click.get_current_context
        _click.get_current_context = lambda: _FakeCtx
        try:
            return bench_mod.collect_explicit_cli_keys()
        finally:
            _click.get_current_context = original

    @pytest.mark.parametrize(
        "click_name,expected",
        [
            ("tp", "tensor_parallel_size"),
            ("pp", "pipeline_parallel_size"),
            ("ep", "moe_expert_parallel_size"),
            ("cluster_size", "moe_cluster_parallel_size"),
            ("kv_cache_free_gpu_mem_fraction", "free_gpu_memory_fraction"),
            ("enable_chunked_context", "enable_chunked_prefill"),
            ("max_batch_size", "max_batch_size"),  # unmapped: identity
        ])
    def test_translation(self, click_name, expected):
        assert expected in self._collect({click_name})

    def test_beam_width_does_not_participate(self):
        # `--beam_width` is a SamplingParams flag, not an llm_args field, so
        # it must be left out of the translation map. Otherwise an explicit
        # `--beam_width N` would silently drop YAML's `max_beam_width`
        # without anything in llm_args to replace it.
        explicit = self._collect({"beam_width"})
        assert "max_beam_width" not in explicit
        assert "beam_width" in explicit

    def test_meta_flags_excluded(self):
        assert self._collect({"extra_llm_api_options", "config"}) == set()


@pytest.mark.cpu_only
class TestDisaggLauncherKwargsPreservation:
    """Regression tests for `_build_llm_args_from_disagg_server_cfg`.

    The disagg launcher takes a single `server_cfg.other_args` dict and
    must produce an llm_args dict that contains every user-set field —
    including kwargs that fell through `get_llm_args`'s named signature
    into its `**llm_args_extra_dict` catch-all (e.g. `quant_config`,
    `lora_config`, `pytorch_backend_config`).
    """

    def test_extra_kwargs_survive(self):
        from tensorrt_llm.commands.serve import \
            _build_llm_args_from_disagg_server_cfg

        other_args = {
            "model": llama_model_path,
            "backend": "pytorch",
            "tensor_parallel_size": 1,
            "gpus_per_node": 1,
            # These do not match get_llm_args's named params; they go into
            # **llm_args_extra_dict and must reach the LLM constructor.
            "quant_config": {
                "quant_algo": "FP8"
            },
            "lora_config": {
                "lora_dir": ["/tmp/lora-test"]
            },
        }

        final = _build_llm_args_from_disagg_server_cfg(other_args)

        assert "quant_config" in final
        assert "lora_config" in final
        assert isinstance(final["quant_config"], QuantConfig)
        assert isinstance(final["lora_config"], LoraConfig)

    def test_default_valued_named_params_survive(self):
        """A disagg-YAML field equal to its LlmArgs class default survives."""
        from tensorrt_llm.commands.serve import \
            _build_llm_args_from_disagg_server_cfg

        other_args = {
            "model": llama_model_path,
            "backend": "pytorch",
            "tensor_parallel_size": 1,  # equals LlmArgs class default
            "gpus_per_node": 1,
        }
        final = _build_llm_args_from_disagg_server_cfg(other_args)
        assert final.get("tensor_parallel_size") == 1


@pytest.mark.cpu_only
class TestTorchLlmArgsCudaGraphSettings:

    def test_cuda_graph_batch_sizes_case_0(self):
        # set both cuda_graph_batch_sizes and cuda_graph_config.max_batch_size, and
        # cuda_graph_batch_sizes is not equal to generated
        with pytest.raises(ValueError):
            TorchLlmArgs(
                model=llama_model_path,
                cuda_graph_config=CudaGraphConfig(batch_sizes=[1, 2, 3],
                                                  max_batch_size=128),
            )

    def test_cuda_graph_batch_sizes_case_0_1(self):
        # set both cuda_graph_batch_sizes and cuda_graph_config.max_batch_size, and
        # cuda_graph_batch_sizes is equal to generated
        args = TorchLlmArgs(
            model=llama_model_path,
            cuda_graph_config=CudaGraphConfig(
                batch_sizes=CudaGraphConfig._generate_cuda_graph_batch_sizes(
                    128, True),
                enable_padding=True,
                max_batch_size=128))
        assert args.cuda_graph_config.batch_sizes == CudaGraphConfig._generate_cuda_graph_batch_sizes(
            128, True)
        assert args.cuda_graph_config.max_batch_size == 128

    def test_cuda_graph_batch_sizes_case_1(self):
        # set cuda_graph_batch_sizes only
        args = TorchLlmArgs(model=llama_model_path,
                            cuda_graph_config=CudaGraphConfig(
                                batch_sizes=[1, 2, 4], enable_padding=True))
        assert args.cuda_graph_config.batch_sizes == [1, 2, 4]

    def test_cuda_graph_batch_sizes_case_2(self):
        # set cuda_graph_config.max_batch_size only
        args = TorchLlmArgs(model=llama_model_path,
                            cuda_graph_config=CudaGraphConfig(
                                max_batch_size=128, enable_padding=True))
        assert args.cuda_graph_config.batch_sizes == CudaGraphConfig._generate_cuda_graph_batch_sizes(
            128, True)
        assert args.cuda_graph_config.max_batch_size == 128

    def test_cuda_graph_config_legacy_alias_uses_decode_config(self):
        config = CudaGraphConfig(batch_sizes=[1, 2, 4], enable_padding=True)

        assert isinstance(config, DecodeCudaGraphConfig)
        assert config.mode == "decode"
        assert config.batch_sizes == [1, 2, 4]

    def test_cuda_graph_config_accepts_encoder_config(self):
        args = TorchLlmArgs(model=llama_model_path,
                            cuda_graph_config=EncodeCudaGraphConfig(
                                batch_sizes=[1, 4],
                                num_tokens=[16, 64],
                                seq_lens=[8, 32],
                                enable_padding=True,
                            ))

        assert isinstance(args.cuda_graph_config, EncodeCudaGraphConfig)
        assert args.cuda_graph_config.mode == "encode"
        assert args.cuda_graph_config.num_tokens == [16, 64]
        assert args.cuda_graph_config.max_num_token == 64
        assert args.cuda_graph_config.seq_lens == [8, 32]
        assert args.cuda_graph_config.max_seq_len == 32

    def test_encoder_decoder_cuda_graph_user_interface(self):
        """EncodeCudaGraphConfig round-trips through TorchLlmArgs as the user writes it."""
        encoder_config = EncodeCudaGraphConfig(
            batch_sizes=[1, 4],
            num_tokens=[16, 64],
            seq_lens=[8, 32],
            enable_padding=True,
        )
        args = TorchLlmArgs(
            model=llama_model_path,
            encoder_max_batch_size=4,
            cuda_graph_config=DecodeCudaGraphConfig(
                batch_sizes=[1, 4],
                enable_padding=True,
            ),
            encoder_cuda_graph_config=encoder_config,
        )

        assert isinstance(args.cuda_graph_config, DecodeCudaGraphConfig)
        assert isinstance(args.encoder_cuda_graph_config, EncodeCudaGraphConfig)
        assert args.encoder_cuda_graph_config.batch_sizes == [1, 4]
        assert args.enable_encoder_decoder_mixed_cuda_graph

        disabled_args = TorchLlmArgs(
            model=llama_model_path,
            encoder_max_batch_size=4,
            encoder_cuda_graph_config=encoder_config,
            enable_encoder_decoder_mixed_cuda_graph=False,
        )

        assert not disabled_args.enable_encoder_decoder_mixed_cuda_graph

        # Batch sizes alone are valid. An encoder whose input is a fixed-shape
        # per-request feature tensor (Whisper) derives num_tokens / seq_lens
        # from the model, so which kind of encoder the model has decides
        # whether they are required — a question the config cannot answer.
        # `LLM._reject_token_encoder_config_without_buckets` asks the model
        # class, and the model engine asks the loaded model.
        feature_args = TorchLlmArgs(
            model=llama_model_path,
            encoder_max_batch_size=4,
            encoder_cuda_graph_config=EncodeCudaGraphConfig(
                batch_sizes=[1, 4],
                enable_padding=True,
            ),
        )

        assert feature_args.encoder_cuda_graph_config.batch_sizes == [1, 4]
        assert not feature_args.encoder_cuda_graph_config.num_tokens
        assert not feature_args.encoder_cuda_graph_config.seq_lens

    def test_encoder_cuda_graph_config_validation(self):
        """encoder_cuda_graph_config is rejected without encoder_max_batch_size."""
        with pytest.raises(
                ValidationError,
                match="encoder_cuda_graph_config requires encoder_max_batch_size"
        ):
            TorchLlmArgs(
                model=llama_model_path,
                encoder_cuda_graph_config=EncodeCudaGraphConfig(
                    batch_sizes=[1, 4],
                    num_tokens=[16, 64],
                    seq_lens=[8, 32],
                    enable_padding=True,
                ),
            )

        # `encoder_cuda_graph_config` is the encoder-decoder knob; an
        # encode-only model configures its single forward through
        # `cuda_graph_config` instead.
        with pytest.raises(
                ValidationError,
                match="encoder_cuda_graph_config is for encoder-decoder"):
            TorchLlmArgs(
                model=llama_model_path,
                encode_only=True,
                encoder_max_batch_size=4,
                encoder_cuda_graph_config=EncodeCudaGraphConfig(
                    batch_sizes=[1, 4],
                    num_tokens=[16, 64],
                    seq_lens=[8, 32],
                    enable_padding=True,
                ),
            )

    @staticmethod
    def _bucketless_encoder_llm(architectures, is_encoder_decoder=True):
        """A bare LLM carrying only what the bucket pre-check reads."""
        llm = TorchLLM.__new__(TorchLLM)
        llm.args = TorchLlmArgs(
            model=llama_model_path,
            encoder_max_batch_size=4,
            encoder_cuda_graph_config=EncodeCudaGraphConfig(
                batch_sizes=[1, 4],
                enable_padding=True,
            ),
        )
        llm._hf_model_config = (SimpleNamespace(
            architectures=architectures, is_encoder_decoder=is_encoder_decoder)
                                if architectures is not None else None)
        return llm

    def test_token_encoder_without_buckets_is_rejected_before_weights_load(
            self):
        """A token encoder missing buckets is rejected at config time, before weights load."""

        # The model class settles token-vs-feature without an instance, so
        # the user learns now rather than after weights load.
        class _TokenEncoder:
            pass

        llm = self._bucketless_encoder_llm(["T5ForConditionalGeneration"])
        with (patch(
                "tensorrt_llm._torch.models.modeling_utils."
                "get_registered_model_class",
                return_value=_TokenEncoder)):
            with pytest.raises(ValueError, match="consumes packed tokens"):
                llm._reject_token_encoder_config_without_buckets()

    def test_feature_encoder_without_buckets_is_accepted(self):
        """A feature encoder may omit num_tokens/seq_lens; it derives both from the model."""

        # Whisper derives both lists from the model: the same config is
        # complete for it, and rejecting it would break every Whisper run.
        class _FeatureEncoder:

            def encoder_graph_spec(self):
                """Stand-in Whisper-shaped encoder contract."""
                return ((480000, ), torch.float32, 1500)

        llm = self._bucketless_encoder_llm(["WhisperForConditionalGeneration"])
        with (patch(
                "tensorrt_llm._torch.models.modeling_utils."
                "get_registered_model_class",
                return_value=_FeatureEncoder)):
            llm._reject_token_encoder_config_without_buckets()

    @pytest.mark.parametrize("architectures", [[], ["SomeUnregisteredArch"]])
    def test_an_unresolved_architecture_defers_to_the_model_engine(
            self, architectures):
        """An unregistered architecture defers the bucket check to the model engine."""
        # Out-of-tree models register in the worker, not here. Guessing would
        # reject a feature encoder the engine goes on to accept.
        llm = self._bucketless_encoder_llm(architectures)
        with (patch(
                "tensorrt_llm._torch.models.modeling_utils."
                "get_registered_model_class",
                return_value=None)):
            llm._reject_token_encoder_config_without_buckets()

    @pytest.mark.parametrize("field,value", [
        ("model_kwargs", {
            "architectures": ["WhisperForConditionalGeneration"]
        }),
        ("checkpoint_format", "MX"),
        ("checkpoint_loader", object()),
    ])
    def test_a_loader_that_picks_the_class_is_never_second_guessed(
            self, field, value):
        """When a checkpoint loader picks the class, the registry must not be consulted."""
        # These all reach `checkpoint_loader.load_config()`, where the engine
        # gets its class, so the on-disk architecture may not be the one it
        # builds. The registry must not even be consulted.
        llm = self._bucketless_encoder_llm(["T5ForConditionalGeneration"])
        setattr(llm.args, field, value)
        with (patch("tensorrt_llm._torch.models.modeling_utils."
                    "get_registered_model_class")) as resolve:
            llm._reject_token_encoder_config_without_buckets()
        resolve.assert_not_called()

    def test_a_decoder_only_model_is_left_to_the_model_engine(self):
        """A decoder-only model skips the encoder bucket check entirely."""
        # No encoder at all: the engine's "consumes packed tokens" wording
        # would only mislead, and skipping keeps the model import off this path.
        llm = self._bucketless_encoder_llm(["LlamaForCausalLM"],
                                           is_encoder_decoder=False)
        with (patch("tensorrt_llm._torch.models.modeling_utils."
                    "get_registered_model_class")) as resolve:
            llm._reject_token_encoder_config_without_buckets()
        resolve.assert_not_called()

    def test_cuda_graph_config_infers_encode_mode_from_raw_dict(self):
        args = TorchLlmArgs(
            model=llama_model_path,
            cuda_graph_config={
                "batch_sizes": [1, 4],
                "num_tokens": [16, 64],
                "seq_lens": [8, 32],
                "enable_padding": True,
            },
        )

        assert isinstance(args.cuda_graph_config, EncodeCudaGraphConfig)
        assert args.cuda_graph_config.mode == "encode"

    def test_cuda_graph_config_infers_decode_mode_from_raw_dict(self):
        args = TorchLlmArgs(
            model=llama_model_path,
            cuda_graph_config={
                "batch_sizes": [1, 4],
                "enable_padding": True,
            },
        )

        assert isinstance(args.cuda_graph_config, DecodeCudaGraphConfig)
        assert args.cuda_graph_config.mode == "decode"

    @pytest.mark.parametrize("max_batch_size", [64, 129, 320])
    def test_generate_cuda_graph_batch_sizes_padding_edge_cases(
            self, max_batch_size):
        # All sizes must be <= max_batch_size, sorted, and include max_batch_size
        batch_sizes = CudaGraphConfig._generate_cuda_graph_batch_sizes(
            max_batch_size, enable_padding=True)
        assert all(s <= max_batch_size for s in batch_sizes)
        assert batch_sizes == sorted(batch_sizes)
        assert max_batch_size in batch_sizes


@pytest.mark.cpu_only
class TestPiecewiseCudaGraphCaptureDefaults:
    """Piecewise CUDA graph capture-set defaults and reachable-ceiling filter.

    Three invariants are exercised:

    1. `TorchLlmArgs.prefill_capture_num_tokens` defaults to a fixed
       powers-of-2 + 256-stride list when a prefill CUDA graph backend is
       enabled. The deprecated `TorchCompileConfig.capture_num_tokens` stays
       `None` unless explicitly set. The fixed list keeps the capture set small
       to bound startup time and CUDA graph memory; the model-engine filter
       (invariants 2 and 3) clamps out-of-range entries to the reachable ceiling
       and never invents sizes beyond this list.
    2. `filter_prefill_capture_num_tokens` caps the candidate list at
       `max_batch_size * (max_seq_len - 1)` --
       the largest forward-pass `num_tokens` the warmup builder can
       construct, since every in-flight request must leave room for at
       least one decode token.
    3. Candidates above the reachable ceiling are clamped down to the
       ceiling (a requested 128 becomes 127), and no size beyond the
       user's list is ever invented (an appended far ceiling would make
       runtime padding execute the full ceiling shape for every
       iteration in the gap).
    """

    _EXPECTED_DEFAULT_CAPTURE_NUM_TOKENS = [2**i for i in range(8)] + list(
        range(256, 3073, 256))

    def test_prefill_capture_num_tokens_uses_plain_int_list(self):
        annotation = TorchLlmArgs.model_fields[
            "prefill_capture_num_tokens"].annotation
        list_annotation = get_args(annotation)[0]
        assert get_origin(list_annotation) is list
        assert get_args(list_annotation) == (int, )

    def test_breakable_uses_default_capture_buckets(self):
        args = TorchLlmArgs(
            model=llama_model_path,
            prefill_cuda_graph_backend=PrefillCudaGraphBackend.BREAKABLE)
        assert args.prefill_capture_num_tokens == self._EXPECTED_DEFAULT_CAPTURE_NUM_TOKENS
        assert args.torch_compile_config is None

    def test_piecewise_new_config_enables_default_torch_compile(self):
        args = TorchLlmArgs(
            model=llama_model_path,
            prefill_cuda_graph_backend=PrefillCudaGraphBackend.PIECEWISE,
            prefill_capture_num_tokens=[512, 128, 512])
        assert args.torch_compile_config == TorchCompileConfig()
        assert args.prefill_capture_num_tokens == [512, 128, 512]

    def test_legacy_piecewise_config_maps_to_new_fields(self):
        args = TorchLlmArgs(model=llama_model_path,
                            torch_compile_config=TorchCompileConfig(
                                enable_piecewise_cuda_graph=True,
                                compile_only_piecewise_graphs=True,
                                capture_num_tokens=[128, 256]))
        assert args.prefill_cuda_graph_backend == PrefillCudaGraphBackend.PIECEWISE
        assert args.prefill_capture_num_tokens == [256, 128]
        assert args.torch_compile_config.compile_only_piecewise_graphs

    def test_compile_only_piecewise_graphs_requires_piecewise_backend(self):
        with pytest.raises(ValueError, match="requires.*piecewise"):
            TorchLlmArgs(model=llama_model_path,
                         torch_compile_config=TorchCompileConfig(
                             compile_only_piecewise_graphs=True))

    def test_compile_only_piecewise_graphs_supports_attention_dp(self):
        args = TorchLlmArgs(
            model=llama_model_path,
            enable_attention_dp=True,
            prefill_cuda_graph_backend=PrefillCudaGraphBackend.PIECEWISE,
            torch_compile_config=TorchCompileConfig(
                compile_only_piecewise_graphs=True))
        assert args.enable_attention_dp
        assert args.torch_compile_config.compile_only_piecewise_graphs

    def test_explicit_new_buckets_with_legacy_piecewise_enable(self):
        args = TorchLlmArgs(model=llama_model_path,
                            prefill_capture_num_tokens=[128, 256],
                            torch_compile_config=TorchCompileConfig(
                                enable_piecewise_cuda_graph=True))
        assert args.prefill_cuda_graph_backend == PrefillCudaGraphBackend.PIECEWISE
        assert args.prefill_capture_num_tokens == [128, 256]

    def test_explicit_legacy_and_new_config_conflicts(self):
        with pytest.raises(ValueError, match="conflicts"):
            TorchLlmArgs(
                model=llama_model_path,
                prefill_cuda_graph_backend=PrefillCudaGraphBackend.BREAKABLE,
                torch_compile_config=TorchCompileConfig(
                    enable_piecewise_cuda_graph=True))

        with pytest.raises(ValueError, match="conflicts"):
            TorchLlmArgs(
                model=llama_model_path,
                prefill_cuda_graph_backend=PrefillCudaGraphBackend.PIECEWISE,
                prefill_capture_num_tokens=[128],
                torch_compile_config=TorchCompileConfig(
                    enable_piecewise_cuda_graph=True, capture_num_tokens=[256]))

    def test_breakable_rejects_explicit_torch_compile(self):
        with pytest.raises(ValueError, match="does not support"):
            TorchLlmArgs(
                model=llama_model_path,
                prefill_cuda_graph_backend=PrefillCudaGraphBackend.BREAKABLE,
                torch_compile_config=TorchCompileConfig())

    def test_breakable_allows_speculative_decoding(self):
        speculative_config = MTPDecodingConfig(max_draft_len=1)
        args = TorchLlmArgs(
            model=llama_model_path,
            prefill_cuda_graph_backend=PrefillCudaGraphBackend.BREAKABLE,
            speculative_config=speculative_config)
        assert args.speculative_config == speculative_config

    @pytest.mark.parametrize("lora_kwargs", [
        {
            "enable_lora": True
        },
        {
            "lora_config": LoraConfig(lora_target_modules=["attn_q"])
        },
    ])
    def test_breakable_rejects_lora(self, lora_kwargs):
        with pytest.raises(ValueError, match="LoRA"):
            TorchLlmArgs(
                model=llama_model_path,
                prefill_cuda_graph_backend=PrefillCudaGraphBackend.BREAKABLE,
                **lora_kwargs,
            )

    def test_prefill_filter_sorts_dedupes_and_drops_nonpositive(self):
        from tensorrt_llm._torch.pyexecutor.engine.cuda_graph import \
            filter_prefill_capture_num_tokens

        kept, unrecordable = filter_prefill_capture_num_tokens(
            [256, 0, -1, 128, 256],
            max_num_tokens=512,
            max_batch_size=1,
            max_seq_len=513,
        )
        assert kept == [128, 256]
        assert unrecordable == []

    def test_torch_compile_config_does_not_populate_legacy_capture_buckets(
            self):
        config = TorchCompileConfig(enable_piecewise_cuda_graph=True)
        assert config.capture_num_tokens is None

    def test_torch_compile_config_capture_num_tokens_stays_none_when_piecewise_disabled(
            self):
        """No default is populated when piecewise is off.

        The capture set is irrelevant in this case; populating it would
        be misleading in serialized configs.
        """
        config = TorchCompileConfig(enable_piecewise_cuda_graph=False)
        assert config.capture_num_tokens is None

    def test_torch_compile_config_capture_num_tokens_user_override_preserved(
            self):
        """User-supplied `capture_num_tokens` is not overwritten by the default."""
        user_list = [4, 8, 16]
        config = TorchCompileConfig(enable_piecewise_cuda_graph=True,
                                    capture_num_tokens=user_list)
        # `validate_capture_num_tokens` dedupes and reverse-sorts.
        assert config.capture_num_tokens == sorted(set(user_list), reverse=True)

    def test_torch_llm_args_prefill_buckets_default_when_piecewise_enabled(
            self):
        args = TorchLlmArgs(
            model=llama_model_path,
            max_batch_size=1,
            max_seq_len=128,
            max_beam_width=10,
            enable_chunked_prefill=True,
            cuda_graph_config=CudaGraphConfig(max_batch_size=128,
                                              enable_padding=True),
            torch_compile_config=TorchCompileConfig(
                enable_piecewise_cuda_graph=True),
        )
        assert args.prefill_capture_num_tokens == self._EXPECTED_DEFAULT_CAPTURE_NUM_TOKENS
        assert args.torch_compile_config.capture_num_tokens is None

    def test_piecewise_filter_never_invents_far_ceiling(self):
        """A ceiling far above the largest candidate is NOT added.

        Runtime padding rounds each iteration up to the nearest captured
        size, so an invented far ceiling (e.g. 65536 over a list topping
        out at 13914) would make every iteration in the gap execute the
        full ceiling shape. The filter must never invent sizes the user
        did not request.
        """
        from tensorrt_llm._torch.pyexecutor.engine.cuda_graph import \
            filter_prefill_capture_num_tokens

        candidates = [512, 1024, 2048, 4096, 8192, 13914]
        kept, unrecordable = filter_prefill_capture_num_tokens(
            candidates,
            max_num_tokens=65536,
            max_batch_size=896,
            max_seq_len=32768,
        )
        assert kept == candidates
        assert unrecordable == []

    def test_piecewise_filter_clamps_multiple_oversized_candidates(self):
        """All above-ceiling candidates collapse to one ceiling entry."""
        from tensorrt_llm._torch.pyexecutor.engine.cuda_graph import \
            filter_prefill_capture_num_tokens

        kept, unrecordable = filter_prefill_capture_num_tokens(
            [64, 120, 128, 200, 256],
            max_num_tokens=256,
            max_batch_size=1,
            max_seq_len=128,
        )
        # Ceiling: 1 * (128 - 1) = 127; 128/200/256 clamp to 127, deduped.
        assert kept == [64, 120, 127]
        assert unrecordable == [128, 200, 256]

    def test_piecewise_filter_clamps_entries_above_reachable_ceiling(self):
        """Clamp candidates above `max_batch_size * (max_seq_len - 1)`.

        Entries above the ceiling cannot be recorded by the warmup loop;
        they are clamped down to the ceiling and surfaced in
        `unrecordable` so the warning fires. ISLs in the gap still get a
        graph at the nearest recordable size.
        """
        from tensorrt_llm._torch.pyexecutor.engine.cuda_graph import \
            filter_prefill_capture_num_tokens

        candidates = CudaGraphConfig._generate_cuda_graph_batch_sizes(
            128, enable_padding=True)
        max_capturable = 1 * (128 - 1)
        # Precondition: candidate list contains at least one entry above
        # the reachable ceiling, otherwise the assertions below are vacuous.
        assert any(i > max_capturable for i in candidates), (
            "Test precondition no longer holds: cuda_graph_batch_sizes "
            f"for max_batch_size=128 no longer contains entries above "
            f"{max_capturable}. Update this test if CudaGraphConfig "
            "behavior changed.")

        kept, unrecordable = filter_prefill_capture_num_tokens(
            candidates,
            max_num_tokens=128,
            max_batch_size=1,
            max_seq_len=128,
        )

        assert kept[-1] == max_capturable  # ceiling appended
        assert 120 in kept  # densely-packed entries below ceiling preserved
        assert 128 not in kept
        assert unrecordable == [128]

    def test_piecewise_filter_keeps_all_entries_when_within_ceiling(self):
        """Keep all candidates when the largest fits within the ceiling.

        Symmetric case: when `max_batch_size * (max_seq_len - 1)` is at
        least as large as the biggest candidate, nothing is dropped and
        `unrecordable` is empty. The ceiling (128 here) coincides with the
        largest candidate so no extra entry is appended.
        """
        from tensorrt_llm._torch.pyexecutor.engine.cuda_graph import \
            filter_prefill_capture_num_tokens

        candidates = CudaGraphConfig._generate_cuda_graph_batch_sizes(
            128, enable_padding=True)
        kept, unrecordable = filter_prefill_capture_num_tokens(
            candidates,
            max_num_tokens=129,
            max_batch_size=1,
            max_seq_len=129,
        )
        assert kept[-1] == 128
        assert 128 in kept
        # Ceiling (128) was already in candidates, must not be duplicated.
        assert kept.count(128) == 1
        assert unrecordable == []

    def test_piecewise_filter_does_not_double_append_ceiling(self):
        """Ceiling already present in candidates -> not duplicated."""
        from tensorrt_llm._torch.pyexecutor.engine.cuda_graph import \
            filter_prefill_capture_num_tokens

        kept, _ = filter_prefill_capture_num_tokens(
            [1, 64, 128],
            max_num_tokens=129,
            max_batch_size=1,
            max_seq_len=129,
        )
        assert kept == [1, 64, 128]

    def test_piecewise_filter_returns_empty_when_ceiling_is_zero(self):
        """`max_seq_len=1` -> ceiling 0 -> nothing captured.

        With ceiling 0 every positive candidate is unrecordable and the
        ceiling itself is not appended, so the warning "exceeds reachable
        ceiling 0; raise max_seq_len" fires for the full candidate list.
        """
        from tensorrt_llm._torch.pyexecutor.engine.cuda_graph import \
            filter_prefill_capture_num_tokens

        kept, unrecordable = filter_prefill_capture_num_tokens(
            [1, 2, 4],
            max_num_tokens=8,
            max_batch_size=1,
            max_seq_len=1,
        )
        assert kept == []
        assert unrecordable == [1, 2, 4]

    def test_piecewise_filter_keeps_small_candidates_unchanged(self):
        """No candidate above the ceiling -> the list is used as-is.

        The ceiling (1016 here) is not appended; iterations above the
        largest candidate run eagerly at their true size.
        """
        from tensorrt_llm._torch.pyexecutor.engine.cuda_graph import \
            filter_prefill_capture_num_tokens

        kept, _ = filter_prefill_capture_num_tokens(
            [1, 2, 4, 8],
            max_num_tokens=1024,
            max_batch_size=8,
            max_seq_len=128,
        )
        # Ceiling: 8 * (128 - 1) = 1016 -- far above max candidate 8.
        assert kept == [1, 2, 4, 8]


class TestTorchLlmArgs:

    @print_traceback_on_error
    def test_runtime_sizes(self):
        with TorchLLM(llama_model_path,
                      max_beam_width=1,
                      max_num_tokens=256,
                      max_seq_len=128,
                      max_batch_size=8) as llm:
            assert llm.args.max_beam_width == 1
            assert llm.args.max_num_tokens == 256
            assert llm.args.max_seq_len == 128
            assert llm.args.max_batch_size == 8

            (
                max_beam_width,
                max_num_tokens,
                max_seq_len,
                max_batch_size,
            ) = llm.args.get_runtime_sizes()
            assert max_beam_width == 1
            assert max_num_tokens == 256
            assert max_seq_len == 128
            assert max_batch_size == 8

    @pytest.mark.cpu_only
    def test_dynamic_setattr(self):
        with pytest.raises(ValidationError):
            # pyrefly: ignore [unexpected-keyword]
            args = TorchLlmArgs(model=llama_model_path, invalid_arg=1)

        with pytest.raises(ValueError):
            args = TorchLlmArgs(model=llama_model_path)
            # pyrefly: ignore [missing-attribute]
            args.invalid_arg = 1

    @pytest.mark.cpu_only
    def test_speculative_model_alias(self):
        spec_config = EagleDecodingConfig(
            max_draft_len=3,
            speculative_model_dir="/path/to/model",
        )

        args = TorchLlmArgs(model=llama_model_path,
                            speculative_config=spec_config)
        assert args.speculative_model == "/path/to/model"

    @pytest.mark.cpu_only
    @print_traceback_on_error
    def test_model_kwargs_with_num_hidden_layers(self):
        config_no_kwargs = ModelConfig.from_pretrained(
            llama_model_path).pretrained_config
        model_kwargs = {'num_hidden_layers': 2}
        config_with_kwargs = ModelConfig.from_pretrained(
            llama_model_path, model_kwargs=model_kwargs).pretrained_config
        assert config_no_kwargs.num_hidden_layers != config_with_kwargs.num_hidden_layers
        assert config_with_kwargs.num_hidden_layers == 2


@pytest.mark.cpu_only
class TestStrictBaseModelArbitraryArgs:
    """Test that StrictBaseModel prevents arbitrary arguments from being accepted."""

    def test_cuda_graph_config_arbitrary_args(self):
        """Test that CudaGraphConfig rejects arbitrary arguments."""
        # Valid arguments should work
        config = CudaGraphConfig(batch_sizes=[1, 2, 4], max_batch_size=4)
        assert config.batch_sizes == [1, 2, 4]
        assert config.max_batch_size == 4

        # Arbitrary arguments should be rejected
        with pytest.raises(ValidationError) as exc_info:
            CudaGraphConfig(batch_sizes=[1, 2, 4], invalid_arg="should_fail")
        assert "invalid_arg" in str(exc_info.value)

    def test_moe_config_arbitrary_args(self):
        """Test that MoeConfig rejects arbitrary arguments."""
        # Valid arguments should work
        config = MoeConfig(backend="CUTLASS", max_num_tokens=1024)
        assert config.backend == "CUTLASS"
        assert config.max_num_tokens == 1024

        # Arbitrary arguments should be rejected
        with pytest.raises(ValidationError) as exc_info:
            MoeConfig(backend="CUTLASS", unknown_field="should_fail")
        assert "unknown_field" in str(exc_info.value)

    def test_calib_config_arbitrary_args(self):
        """Test that CalibConfig rejects arbitrary arguments."""
        # Valid arguments should work
        config = CalibConfig(device="cuda", calib_batches=512)
        assert config.device == "cuda"
        assert config.calib_batches == 512

        # Arbitrary arguments should be rejected
        with pytest.raises(ValidationError) as exc_info:
            CalibConfig(device="cuda", extra_field="should_fail")
        assert "extra_field" in str(exc_info.value)

    def test_decoding_base_config_arbitrary_args(self):
        """Test that DecodingBaseConfig rejects arbitrary arguments."""
        # Valid arguments should work
        config = DecodingBaseConfig(max_draft_len=10)
        assert config.max_draft_len == 10

        # Arbitrary arguments should be rejected
        with pytest.raises(ValidationError) as exc_info:
            DecodingBaseConfig(max_draft_len=10, random_field="should_fail")
        assert "random_field" in str(exc_info.value)

    def test_dynamic_batch_config_arbitrary_args(self):
        """Test that DynamicBatchConfig rejects arbitrary arguments."""
        # Valid arguments should work
        config = DynamicBatchConfig(enable_batch_size_tuning=True,
                                    enable_max_num_tokens_tuning=True,
                                    dynamic_batch_moving_average_window=8)
        assert config.enable_batch_size_tuning == True

        # Arbitrary arguments should be rejected
        with pytest.raises(ValidationError) as exc_info:
            DynamicBatchConfig(enable_batch_size_tuning=True,
                               enable_max_num_tokens_tuning=True,
                               dynamic_batch_moving_average_window=8,
                               fake_param="should_fail")
        assert "fake_param" in str(exc_info.value)

    def test_scheduler_config_arbitrary_args(self):
        """Test that SchedulerConfig rejects arbitrary arguments."""
        # Valid arguments should work
        config = SchedulerConfig(
            capacity_scheduler_policy=CapacitySchedulerPolicy.MAX_UTILIZATION)
        assert config.capacity_scheduler_policy == CapacitySchedulerPolicy.MAX_UTILIZATION

        # Arbitrary arguments should be rejected
        with pytest.raises(ValidationError) as exc_info:
            SchedulerConfig(capacity_scheduler_policy=CapacitySchedulerPolicy.
                            MAX_UTILIZATION,
                            invalid_option="should_fail")
        assert "invalid_option" in str(exc_info.value)

    def test_peft_cache_config_arbitrary_args(self):
        """Test that PeftCacheConfig rejects arbitrary arguments."""
        # Valid arguments should work
        config = PeftCacheConfig(num_host_module_layer=1,
                                 num_device_module_layer=1)
        assert config.num_host_module_layer == 1
        assert config.num_device_module_layer == 1

        # Arbitrary arguments should be rejected
        with pytest.raises(ValidationError) as exc_info:
            PeftCacheConfig(num_host_module_layer=1,
                            unexpected_field="should_fail")
        assert "unexpected_field" in str(exc_info.value)

    def test_kv_cache_config_arbitrary_args(self):
        """Test that KvCacheConfig rejects arbitrary arguments."""
        # Valid arguments should work
        config = KvCacheConfig(enable_block_reuse=True, max_tokens=1024)
        assert config.enable_block_reuse == True
        assert config.max_tokens == 1024

        # Arbitrary arguments should be rejected
        with pytest.raises(ValidationError) as exc_info:
            KvCacheConfig(enable_block_reuse=True,
                          non_existent_field="should_fail")
        assert "non_existent_field" in str(exc_info.value)

    def test_cache_transceiver_config_arbitrary_args(self):
        """Test that CacheTransceiverConfig rejects arbitrary arguments."""
        # Valid arguments should work
        config = CacheTransceiverConfig(backend="UCX",
                                        max_tokens_in_buffer=1024)
        assert config.backend == "UCX"
        assert config.max_tokens_in_buffer == 1024
        assert config.kv_transfer_poll_interval_ms == 5000

        # kv_cache_bounce_size_mb defaults to off (0), accepts a positive size, and rejects
        # negatives at the Pydantic boundary (ge=0).
        assert config.kv_cache_bounce_size_mb == 0
        assert CacheTransceiverConfig(
            kv_cache_bounce_size_mb=384).kv_cache_bounce_size_mb == 384
        with pytest.raises(ValidationError):
            CacheTransceiverConfig(kv_cache_bounce_size_mb=-1)

        # The deprecated agent_bounce_buffer_enable defaults to False and is
        # ignored: True with a zero capacity validates.
        assert config.agent_bounce_buffer_enable is False
        assert config.agent_bounce_params is None
        assert CacheTransceiverConfig(
            agent_bounce_buffer_enable=True).kv_cache_bounce_size_mb == 0

        # Bounce is Python-transceiver-only: the pybind (C++ transceiver) config
        # carries no bounce fields at all. backend must be set: from_string(None)
        # is a pre-existing _to_pybind limit.
        pybind_config = CacheTransceiverConfig(
            backend="NIXL", kv_cache_bounce_size_mb=384)._to_pybind()
        assert not any("bounce" in attr for attr in dir(pybind_config))

        # NIXL agent tuning fields default to backend-aware delay (None -> 2000 us on UCX,
        # 0 us on LIBFABRIC), unset worker count, and opt-in NUMA affinity (False).
        assert config.nixl_progress_thread_delay_us is None
        assert config.nixl_num_workers is None
        assert config.enable_nixl_numa_affinity is False

        custom = CacheTransceiverConfig(
            nixl_progress_thread_delay_us=0,
            nixl_num_workers=2,
            enable_nixl_numa_affinity=True,
        )
        assert custom.nixl_progress_thread_delay_us == 0
        assert custom.nixl_num_workers == 2
        assert custom.enable_nixl_numa_affinity is True

        with pytest.raises(ValidationError):
            CacheTransceiverConfig(nixl_progress_thread_delay_us=-1)
        with pytest.raises(ValidationError):
            CacheTransceiverConfig(nixl_progress_thread_delay_us=2_147_483_648)
        assert CacheTransceiverConfig(
            nixl_progress_thread_delay_us=2_147_483_647
        ).nixl_progress_thread_delay_us == 2_147_483_647
        with pytest.raises(ValidationError):
            CacheTransceiverConfig(nixl_num_workers=0)
        with pytest.raises(ValidationError):
            CacheTransceiverConfig(nixl_num_workers=-2)
        with pytest.raises(ValidationError):
            CacheTransceiverConfig(nixl_num_workers=257)
        with pytest.raises(ValidationError):
            CacheTransceiverConfig(nixl_num_workers=4_294_967_296)

        assert not any("nixl_" in attr for attr in dir(pybind_config))

        # Arbitrary arguments should be rejected
        with pytest.raises(ValidationError) as exc_info:
            CacheTransceiverConfig(backend="UCX", invalid_config="should_fail")
        assert "invalid_config" in str(exc_info.value)

    def test_cache_transceiver_config_agent_bounce_params(self):
        """agent_bounce_params coercion, key/consistency validation, pybind passthrough."""
        # Values are coerced to strings (YAML often yields ints/bools).
        config = CacheTransceiverConfig(kv_cache_bounce_size_mb=512,
                                        agent_bounce_params={
                                            "max_chunk_size": 4096,
                                            "enable_eager_gather": False
                                        })
        assert config.agent_bounce_params == {
            "max_chunk_size": "4096",
            "enable_eager_gather": "False"
        }

        # Params with bounce disabled (capacity 0) are a contradiction: they
        # would be silently ignored, so validation rejects them outright. The
        # deprecated flag does not change that.
        with pytest.raises(ValidationError,
                           match="kv_cache_bounce_size_mb is 0"):
            CacheTransceiverConfig(
                agent_bounce_params={"copy_stream_count": "2"})
        with pytest.raises(ValidationError,
                           match="kv_cache_bounce_size_mb is 0"):
            CacheTransceiverConfig(
                agent_bounce_buffer_enable=True,
                agent_bounce_params={"copy_stream_count": "2"})

        # Unknown keys (here the env-var-style typo WITH the trailing _bytes) are
        # rejected, and the message lists every valid key (spot-check one).
        with pytest.raises(ValidationError,
                           match="max_chunk_size_bytes.*min_descriptor_count"):
            CacheTransceiverConfig(
                kv_cache_bounce_size_mb=512,
                agent_bounce_params={"max_chunk_size_bytes": "4096"})

        # Non-dict input fails cleanly in the coercion validator, not with a bare
        # AttributeError.
        with pytest.raises(ValidationError, match="must be a dict"):
            CacheTransceiverConfig(kv_cache_bounce_size_mb=512,
                                   agent_bounce_params="max_chunk_size=4096")

    def test_cache_transceiver_config_agent_bounce_buffer_enable_is_deprecated_noop(
            self, monkeypatch):
        """agent_bounce_buffer_enable is a deprecated no-op that warns only when True."""
        warnings_seen = []
        monkeypatch.setattr(llm_args_mod.logger, "warning_once",
                            (lambda message, key: warnings_seen.append(
                                (message, key))))

        field = CacheTransceiverConfig.model_fields[
            "agent_bounce_buffer_enable"]
        assert field.json_schema_extra["status"] == "deprecated"

        # True only warns: the config is otherwise identical to the flag-less one.
        config = CacheTransceiverConfig(kv_cache_bounce_size_mb=512,
                                        agent_bounce_buffer_enable=True)
        assert len(warnings_seen) == 1
        message, key = warnings_seen[0]
        assert "deprecated" in message
        assert key == "cache_transceiver_config.agent_bounce_buffer_enable"
        assert config.model_dump(
            exclude={"agent_bounce_buffer_enable"}) == CacheTransceiverConfig(
                kv_cache_bounce_size_mb=512).model_dump(
                    exclude={"agent_bounce_buffer_enable"})
        # Re-validating a full dump (as apply_model_defaults_to_llm_args does)
        # and an explicit False stay silent.
        warnings_seen.clear()
        CacheTransceiverConfig(**CacheTransceiverConfig(
            kv_cache_bounce_size_mb=512).model_dump())
        CacheTransceiverConfig(kv_cache_bounce_size_mb=512,
                               agent_bounce_buffer_enable=False)
        assert warnings_seen == []

    def test_agent_bounce_param_keys_match_cpp_env_knobs(self):
        """AGENT_BOUNCE_PARAM_KEYS must mirror kEnvKnobs in BounceConfig.h (parsed here)."""
        from tensorrt_llm._torch.disaggregation.nixl.bounce_knobs import \
            AGENT_BOUNCE_PARAM_KEYS
        bounce_config_h = (Path(__file__).resolve().parents[3] /
                           "cpp/tensorrt_llm/executor/cache_transmission/"
                           "nixl_utils/bounce/BounceConfig.h")
        if not bounce_config_h.is_file():
            pytest.skip("C++ sources not present (wheel-only checkout)")
        cpp_keys = set(
            re.findall(r'\{"([a-z0-9_]+)",\s*"TRTLLM_NIXL_BOUNCE_',
                       bounce_config_h.read_text()))
        assert cpp_keys, "failed to parse kEnvKnobs from BounceConfig.h"
        python_keys = set(AGENT_BOUNCE_PARAM_KEYS)
        assert python_keys == cpp_keys, (
            f"agent_bounce_params allowlist drifted from kEnvKnobs: "
            f"only in Python: {sorted(python_keys - cpp_keys)}, "
            f"only in C++: {sorted(cpp_keys - python_keys)}")

    def test_torch_compile_config_arbitrary_args(self):
        """Test that TorchCompileConfig rejects arbitrary arguments."""
        # Valid arguments should work
        config = TorchCompileConfig(enable_fullgraph=True,
                                    enable_inductor=False)
        assert config.enable_fullgraph == True
        assert config.enable_inductor == False

        # Arbitrary arguments should be rejected
        with pytest.raises(ValidationError) as exc_info:
            TorchCompileConfig(enable_fullgraph=True,
                               invalid_flag="should_fail")
        assert "invalid_flag" in str(exc_info.value)

    def test_encode_only_rejects_piecewise_cuda_graph(self):
        """Test that encode_only rejects unsupported piecewise CUDA graphs."""
        with pytest.raises(
                ValueError,
                match="encode_only does not support piecewise CUDA graph"):
            TorchLlmArgs(
                model=llama_model_path,
                encode_only=True,
                torch_compile_config=TorchCompileConfig(
                    enable_piecewise_cuda_graph=True),
            )

    def test_encode_only_rejects_mm_encoder_only(self):
        """Test that encode_only and mm_encoder_only cannot both be enabled."""
        with pytest.raises(
                ValueError,
                match="encode_only and mm_encoder_only are mutually exclusive"):
            TorchLlmArgs(
                model=llama_model_path,
                encode_only=True,
                mm_encoder_only=True,
            )

    def test_encoder_data_parallel_rejects_mm_encoder_only(self):
        with pytest.raises(ValueError,
                           match="does not support mm_encoder_only yet"):
            TorchLlmArgs(
                model=llama_model_path,
                tensor_parallel_size=2,
                mm_encoder_only=True,
                multimodal_config=MultimodalConfig(
                    encoder_data_parallel_size=2),
            )

    def test_multimodal_encoder_rejects_encode_only(self):
        """Test that MultimodalEncoder owns mm_encoder_only mode internally."""
        encoder = object.__new__(MultimodalEncoder)
        with pytest.raises(
                ValueError,
                match="MultimodalEncoder does not support encode_only"):
            encoder._validate_mm_args_for_torch_backend({"encode_only": True})

    def test_torch_llm_args_arbitrary_args(self):
        """Test that TorchLlmArgs rejects arbitrary arguments."""
        # Valid arguments should work
        args = TorchLlmArgs(model=llama_model_path, max_batch_size=8)
        assert args.model == llama_model_path
        assert args.max_batch_size == 8

        # Arbitrary arguments should be rejected
        with pytest.raises(ValidationError) as exc_info:
            TorchLlmArgs(
                model=llama_model_path,
                # pyrefly: ignore [unexpected-keyword]
                unsupported_option="should_fail")
        assert "unsupported_option" in str(exc_info.value)

    def test_nested_config_arbitrary_args(self):
        """Test that nested configurations also reject arbitrary arguments."""
        # Test with nested KvCacheConfig
        with pytest.raises(ValidationError) as exc_info:
            KvCacheConfig(enable_block_reuse=True,
                          max_tokens=1024,
                          invalid_nested_field="should_fail")
        assert "invalid_nested_field" in str(exc_info.value)

        # Test with nested SchedulerConfig
        with pytest.raises(ValidationError) as exc_info:
            SchedulerConfig(capacity_scheduler_policy=CapacitySchedulerPolicy.
                            MAX_UTILIZATION,
                            nested_invalid_field="should_fail")
        assert "nested_invalid_field" in str(exc_info.value)

    def test_strict_base_model_inheritance(self):
        """Test that StrictBaseModel properly forbids extra fields."""
        # Verify that StrictBaseModel is properly configured
        assert StrictBaseModel.model_config.get("extra") == "forbid"

        # Test that a simple StrictBaseModel instance rejects arbitrary fields
        class TestConfig(StrictBaseModel):
            field1: str = "default"
            field2: int = 42

        # Valid configuration should work
        config = TestConfig(field1="test", field2=100)
        assert config.field1 == "test"
        assert config.field2 == 100

        # Arbitrary field should be rejected
        with pytest.raises(ValidationError) as exc_info:
            TestConfig(field1="test", field2=100, extra_field="should_fail")
        assert "extra_field" in str(exc_info.value)


@pytest.mark.cpu_only
class TestServeDefaults:

    @pytest.fixture(autouse=True)
    def _patch_device_count(self):
        with patch("tensorrt_llm.commands.serve.device_count", return_value=1):
            yield

    def test_serve_get_llm_args_preserves_model_defaults(self):
        # No explicit CLI flags: only required params and serve-side defaults
        # reach the constructor; everything else is left for YAML / model
        # defaults to provide.
        llm_args, _ = get_llm_args(
            model=llama_model_path,
            backend="pytorch",
            gpus_per_node=1,
        )

        assert "model" in llm_args
        assert "backend" in llm_args
        assert "postprocess_tokenizer_dir" in llm_args

        # PyTorch backend: build_config / scheduler_config stay None and are
        # filtered out.
        assert "build_config" not in llm_args
        assert "scheduler_config" not in llm_args

        # Explicit CLI flags survive the filter.
        llm_args_with_values, _ = get_llm_args(
            model=llama_model_path,
            backend="pytorch",
            gpus_per_node=1,
            max_batch_size=128,
            tensor_parallel_size=4,
            explicit_cli_keys={"max_batch_size", "tensor_parallel_size"},
        )
        assert llm_args_with_values.get("max_batch_size") == 128
        assert llm_args_with_values.get("tensor_parallel_size") == 4

    def test_serve_filters_default_values(self):
        # All defaults, no explicit CLI flags.
        llm_args, _ = get_llm_args(model=llama_model_path,
                                   backend="pytorch",
                                   gpus_per_node=1)

        assert "model" in llm_args
        assert "backend" in llm_args
        assert "postprocess_tokenizer_dir" in llm_args

        assert "build_config" not in llm_args
        assert "scheduler_config" not in llm_args

        # Custom values survive only when listed in explicit_cli_keys.
        llm_args, _ = get_llm_args(
            model=llama_model_path,
            backend="pytorch",
            gpus_per_node=1,
            max_batch_size=128,
            tensor_parallel_size=4,
            explicit_cli_keys={"max_batch_size", "tensor_parallel_size"},
        )

        assert llm_args.get("max_batch_size") == 128
        assert llm_args.get("tensor_parallel_size") == 4

    def test_serve_enable_locality_domain_flag(self):
        llm_args, _ = get_llm_args(model=llama_model_path, backend="pytorch")
        assert llm_args.get("enable_locality_domains", False) is False

        llm_args, _ = get_llm_args(model=llama_model_path,
                                   backend="pytorch",
                                   enable_locality_domains=True)

        assert llm_args["enable_locality_domains"] is True

    @pytest.mark.cpu_only
    @pytest.mark.parametrize("enabled", [False, True])
    @pytest.mark.parametrize("load_format", ["AUTO", "GMS"])
    def test_locality_domains_config_validation(
            self, enabled: bool, load_format: Literal["AUTO", "GMS"]) -> None:
        assert "enable_locality_domains" not in BaseLlmArgs.model_fields
        kwargs = dict(model=llama_model_path,
                      enable_locality_domains=enabled,
                      load_format=load_format)
        if enabled and load_format == "GMS":
            with pytest.raises(ValidationError,
                               match="GMS.*enable_locality_domains"):
                TorchLlmArgs(**kwargs)
        else:
            args = TorchLlmArgs(**kwargs)
            assert args.enable_locality_domains is enabled

    def test_serve_video_pruning_rate_maps_to_multimodal_config(self):
        llm_args, _ = get_llm_args(
            model=llama_model_path,
            backend="pytorch",
            video_pruning_rate=0.5,
            explicit_cli_keys={"video_pruning_rate"},
        )

        assert "video_pruning_rate" not in llm_args
        assert llm_args["multimodal_config"].video_pruning_rate == 0.5

    def test_serve_backend_specific_configs(self):
        # PyTorch backend: build_config / scheduler_config stay None and are
        # filtered out.
        llm_args_pytorch, _ = get_llm_args(model=llama_model_path,
                                           backend="pytorch",
                                           gpus_per_node=1)
        assert "build_config" not in llm_args_pytorch
        assert "scheduler_config" not in llm_args_pytorch

    def test_serve_explicit_cli_default_value_wins_over_yaml(self):
        """Typing --tensor_parallel_size 1 (the default) must beat YAML."""
        llm_args, _ = get_llm_args(
            model=llama_model_path,
            backend="pytorch",
            gpus_per_node=1,
            tensor_parallel_size=1,
            explicit_cli_keys={"tensor_parallel_size"},
        )
        # The CLI value lands in llm_args because it is explicit.
        assert llm_args["tensor_parallel_size"] == 1
        merged = update_llm_args_with_extra_dict(
            llm_args,
            {"tensor_parallel_size": 8},
            explicit_cli_keys={"tensor_parallel_size"},
        )
        assert merged["tensor_parallel_size"] == 1

    def test_serve_generation_config_cli_over_yaml_precedence(self,
                                                              tmp_path) -> None:
        """YAML wins when CLI omits the mode; an explicit CLI mode wins otherwise."""
        config_path = tmp_path / "config.yaml"
        config_path.write_text("generation_config: auto\n", encoding="utf-8")

        with (
            (patch("tensorrt_llm.commands.serve.get_is_diffusion_only_model",
                   return_value=False)),
            (patch("tensorrt_llm.commands.serve.launch_server")) as
                mock_launch_server,
        ):
            serve_main(
                args=["dummy/model", "--config",
                      str(config_path)],
                standalone_mode=False,
            )
            assert mock_launch_server.call_args.kwargs["llm_args"][
                "generation_config"] == "auto"

            mock_launch_server.reset_mock()
            config_path.write_text("generation_config: trtllm\n",
                                   encoding="utf-8")
            serve_main(
                args=[
                    "dummy/model",
                    "--config",
                    str(config_path),
                    "--generation-config",
                    "auto",
                ],
                standalone_mode=False,
            )

            assert mock_launch_server.call_args.kwargs["llm_args"][
                "generation_config"] == "auto"

    @pytest.mark.parametrize(
        ("extra_args", "expected"),
        [
            (["--video_pruning_rate", "0.4"], 0.4),
            ([
                "--video_pruning_rate", "0.4", "--set",
                "multimodal_config.video_pruning_rate=0.6"
            ], 0.6),
            ([
                "--set", "multimodal_config.video_pruning_rate=0.6",
                "--video_pruning_rate", "0.4"
            ], 0.6),
        ],
    )
    def test_serve_video_pruning_rate_precedence(self, tmp_path: Path,
                                                 extra_args: list[str],
                                                 expected: float) -> None:
        config_path = tmp_path / "config.yaml"
        config_path.write_text(
            "multimodal_config:\n  video_pruning_rate: 0.5\n", encoding="utf-8")

        with (
            (patch("tensorrt_llm.commands.serve.get_is_diffusion_only_model",
                   return_value=False)),
            (patch("tensorrt_llm.commands.serve.launch_server")) as
                mock_launch_server,
        ):
            serve_main(
                args=["dummy/model", "--config",
                      str(config_path), *extra_args],
                standalone_mode=False,
            )
            multimodal_config = mock_launch_server.call_args.kwargs["llm_args"][
                "multimodal_config"]
            if isinstance(multimodal_config, BaseModel):
                multimodal_config = multimodal_config.model_dump()
            assert multimodal_config["video_pruning_rate"] == expected

    @pytest.mark.parametrize(
        "field_name",
        ["attention_dp_config", "dwdp_config", "reorder_policy_config"])
    @pytest.mark.parametrize("use_yaml", [False, True])
    def test_serve_set_null_optional_config(self, tmp_path: Path,
                                            field_name: str,
                                            use_yaml: bool) -> None:
        args = ["dummy/model", "--set", f"{field_name}=null"]
        if use_yaml:
            config_path = tmp_path / "config.yaml"
            config_path.write_text(f"{field_name}: {{}}\n", encoding="utf-8")
            args.extend(["--config", str(config_path)])

        with (
            (patch("tensorrt_llm.commands.serve.get_is_diffusion_only_model",
                   return_value=False)),
            (patch("tensorrt_llm.commands.serve.launch_server")) as
                mock_launch_server,
        ):
            serve_main(args=args, standalone_mode=False)

        mock_launch_server.assert_called_once()
        llm_args = mock_launch_server.call_args.kwargs["llm_args"]
        assert field_name in llm_args
        assert llm_args[field_name] is None

    def test_serve_set_rejects_visual_gen(self) -> None:
        with (
            (patch("tensorrt_llm.commands.serve.launch_server")) as
                mock_launch_server,
            (patch("tensorrt_llm.commands.serve.launch_visual_gen_server")) as
                mock_launch_visual_gen_server,
                pytest.raises(click.BadParameter, match="VisualGen"),
        ):
            serve_main(
                args=[
                    "dummy/model", "--enable_visual_gen", "--set",
                    "max_batch_size=8"
                ],
                standalone_mode=False,
            )

        mock_launch_server.assert_not_called()
        mock_launch_visual_gen_server.assert_not_called()

    def test_serve_set_reserved_value_is_redacted(self) -> None:
        sentinel = "do-not-print-this-secret"
        with (
            (patch("tensorrt_llm.commands.serve.get_is_diffusion_only_model",
                   return_value=False)),
                pytest.raises(click.BadParameter,
                              match="not supported by --set") as raised,
        ):
            serve_main(
                args=[
                    "dummy/model", "--set",
                    f"internal_request_auth_key={sentinel}"
                ],
                standalone_mode=False,
            )

        assert sentinel not in str(raised.value)

    def test_serve_set_grpc_checks_effective_frontend_count(self) -> None:
        with (
            (patch("tensorrt_llm.commands.serve.get_is_diffusion_only_model",
                   return_value=False)),
                pytest.raises(
                    click.UsageError,
                    match=
                    "Multiple gRPC frontends require --grpc-protocol openengine"
                ),
        ):
            serve_main(
                args=[
                    "dummy/model", "--grpc", "--set", "num_serve_frontends=2"
                ],
                standalone_mode=False,
            )

    def test_serve_set_grpc_openengine_uses_multiple_frontends(self) -> None:
        with (
            (patch("tensorrt_llm.commands.serve.get_is_diffusion_only_model",
                   return_value=False)),
            (patch("tensorrt_llm.grpc.openengine.server.launch_server")) as
                mock_launch_server,
        ):
            serve_main(
                args=[
                    "dummy/model", "--grpc", "--grpc-protocol", "openengine",
                    "--gpus_per_node", "1", "--set", "num_serve_frontends=2"
                ],
                standalone_mode=False,
            )

        mock_launch_server.assert_called_once()
        assert mock_launch_server.call_args.kwargs["llm_args"][
            "num_serve_frontends"] == 2

    def test_serve_set_does_not_capture_misspelled_options(self) -> None:
        with pytest.raises(click.NoSuchOption):
            serve_main(
                args=["dummy/model", "--max_bach_size", "8"],
                standalone_mode=False,
            )

    def test_serve_is_non_default_or_required_helper(self):
        # Test always_include parameters
        assert is_non_default_or_required("model", "test-model", set())
        assert is_non_default_or_required("backend", "pytorch", set())
        assert is_non_default_or_required("tokenizer", "test-tokenizer", set())

        # Test None values
        assert not is_non_default_or_required("max_batch_size", None, set())

        # Test default values (should return False)
        assert not is_non_default_or_required("tensor_parallel_size", 1, set())
        assert not is_non_default_or_required("pipeline_parallel_size", 1,
                                              set())

        # Test non-default values (should return True)
        assert is_non_default_or_required("tensor_parallel_size", 4, set())
        assert is_non_default_or_required("max_batch_size", 128, set())

        # Test explicit CLI source overrides the default-equals-value check
        assert is_non_default_or_required("tensor_parallel_size", 1,
                                          {"tensor_parallel_size"})
        # Test CLI-derived field (--free_gpu_memory_fraction -> kv_cache_config)
        assert is_non_default_or_required("kv_cache_config", KvCacheConfig(),
                                          {"free_gpu_memory_fraction"})


class TestPyTorchBackendModelDefaults:

    def get_qwen_path(self):
        # Use local model path if available, otherwise use HuggingFace ID
        model_root = llm_models_root()
        if model_root:
            local_path = model_root / "Qwen3/Qwen3-0.6B"
            if local_path.exists():
                return str(local_path)

        # Fallback to HuggingFace model ID
        return "Qwen/Qwen3-0.6B"

    @pytest.fixture(autouse=True)
    def setup(self, monkeypatch, tmp_path):
        self.get_model_defaults_called = False
        self.tmp_path = tmp_path

        def mock_get_model_defaults(cls, llm_args):
            self.get_model_defaults_called = True
            return {
                "enable_chunked_prefill": True,
                "max_batch_size": 999,
                "max_input_len": 12345,
                "kv_cache_config": {
                    "enable_block_reuse": False,
                    "free_gpu_memory_fraction": 0.75,
                }
            }

        self.original_get_model_defaults = getattr(Qwen3ForCausalLM,
                                                   'get_model_defaults', None)
        setattr(Qwen3ForCausalLM, 'get_model_defaults',
                classmethod(mock_get_model_defaults))

        yield

        if self.original_get_model_defaults is None:
            delattr(Qwen3ForCausalLM, 'get_model_defaults')
        else:
            setattr(Qwen3ForCausalLM, 'get_model_defaults',
                    self.original_get_model_defaults)

    @pytest.mark.part0
    def test_model_defaults_application(self):
        self.get_model_defaults_called = False

        with TorchLLM(
                model=self.get_qwen_path(),
                backend='pytorch',
                skip_tokenizer_init=True,
                env_overrides={"TLLM_WORKER_USE_SINGLE_PROCESS": "1"},
        ) as llm:
            assert self.get_model_defaults_called

            modified_args = llm._executor.engine.model_engine.llm_args
            assert modified_args.enable_chunked_prefill == True
            assert modified_args.kv_cache_config.enable_block_reuse == False
            assert modified_args.kv_cache_config.free_gpu_memory_fraction == 0.75

    @pytest.mark.part0
    def test_user_overrides_respected(self):
        self.get_model_defaults_called = False

        with TorchLLM(
                model=self.get_qwen_path(),
                backend='pytorch',
                enable_chunked_prefill=False,
                max_batch_size=42,
                max_input_len=256,
                kv_cache_config=KvCacheConfig(enable_block_reuse=True),
                skip_tokenizer_init=True,
                env_overrides={"TLLM_WORKER_USE_SINGLE_PROCESS": "1"},
        ) as llm:
            assert self.get_model_defaults_called

            modified_args = llm._executor.engine.model_engine.llm_args
            assert modified_args.enable_chunked_prefill == False
            assert modified_args.max_batch_size == 42
            assert modified_args.max_input_len == 256
            assert modified_args.kv_cache_config.enable_block_reuse == True

    @pytest.mark.part0
    def test_partial_user_override(self):
        self.get_model_defaults_called = False

        with TorchLLM(
                model=self.get_qwen_path(),
                backend='pytorch',
                max_batch_size=42,
                skip_tokenizer_init=True,
                env_overrides={"TLLM_WORKER_USE_SINGLE_PROCESS": "1"},
        ) as llm:
            assert self.get_model_defaults_called

            modified_args = llm._executor.engine.model_engine.llm_args
            assert modified_args.max_batch_size == 42
            assert modified_args.enable_chunked_prefill == True
            assert modified_args.kv_cache_config.enable_block_reuse == False

    @pytest.mark.part0
    def test_empty_nested_config_preserves_defaults(self):
        """Passing an empty nested config should not block model defaults.

        This covers the pattern used by tests that conditionally build a
        KvCacheConfig: ``kv_cache_config=KvCacheConfig(...) if cond else
        KvCacheConfig()``.  The else-branch must not shadow model defaults
        like ``enable_block_reuse=False``.
        """
        self.get_model_defaults_called = False

        with TorchLLM(
                model=self.get_qwen_path(),
                backend='pytorch',
                kv_cache_config=KvCacheConfig(),
                skip_tokenizer_init=True,
                env_overrides={"TLLM_WORKER_USE_SINGLE_PROCESS": "1"},
        ) as llm:
            assert self.get_model_defaults_called

            modified_args = llm._executor.engine.model_engine.llm_args
            # Model defaults set enable_block_reuse=False and
            # free_gpu_memory_fraction=0.75.  An empty KvCacheConfig()
            # should not prevent these from being applied.
            assert modified_args.kv_cache_config.enable_block_reuse == False
            assert modified_args.kv_cache_config.free_gpu_memory_fraction == 0.75


def _get_all_llm_args_classes():
    """Get all subclasses of BaseLlmArgs by traversing the class hierarchy."""
    subclasses = []
    to_visit = [BaseLlmArgs]
    while to_visit:
        cls = to_visit.pop()
        for subclass in cls.__subclasses__():
            subclasses.append(subclass)
            to_visit.append(subclass)
    return subclasses


def _get_all_pydantic_models_from_llm_args():
    """Get all Pydantic models referenced by BaseLlmArgs and its subclasses."""
    visited = set()
    models = []

    def extract_types_from_annotation(annotation):
        """Extract all concrete types from an annotation (handles Union, Optional, List, etc.)."""
        args = get_args(annotation)
        if args:
            # Generic type - recurse into all type arguments
            return [
                t for arg in args if arg is not type(None)
                for t in extract_types_from_annotation(arg)
            ]
        elif isinstance(annotation, type):
            return [annotation]
        return []

    def visit_model(model_cls):
        if model_cls in visited:
            return
        if not isinstance(model_cls, type) or not issubclass(
                model_cls, BaseModel):
            return

        visited.add(model_cls)
        models.append(model_cls)

        # Visit all field types
        for field_name, field_info in model_cls.model_fields.items():
            annotation = field_info.annotation
            if annotation is None:
                continue

            # Extract all types from the annotation
            types_in_annotation = extract_types_from_annotation(annotation)
            for type_cls in types_in_annotation:
                if isinstance(type_cls, type) and issubclass(
                        type_cls, BaseModel):
                    visit_model(type_cls)

    # Start with BaseLlmArgs and all its subclasses
    for cls in [BaseLlmArgs] + _get_all_llm_args_classes():
        visit_model(cls)

    return models


def _get_qualified_name(cls: type) -> str:
    """Return the fully qualified name of a class."""
    return f"{cls.__module__}.{cls.__qualname__}"


@pytest.mark.cpu_only
class TestPydanticBestPractices:
    """Ensure that the user-facing LlmArgs and its subfields follow Pydantic best practices.
    """

    # Fields exempt from Pydantic compatibility checks due to typing limitations or other edge cases.
    # Avoid adding to this list unless absolutely necessary, especially if a field is user-facing.
    # Keys are Pydantic model classes, values are lists of field names.
    _COMPATIBILITY_EXEMPT_FIELDS: dict[type, list[str]] = {
        BaseLlmArgs: [
            "batched_logits_processor",  # abstract base class type
            "decoding_config",  # deprecated field, typed as object
            "model_kwargs",  # typed as Dict[str, Any] for flexibility
            "mpi_session",  # abstract base class type
            "tokenizer",  # uses PreTrainedTokenizerBase
        ],
        TorchLlmArgs: [
            "checkpoint_loader",  # abstract base class type
        ],
        UserProvidedDecodingConfig: [
            "drafter",  # abstract base class type
            "resource_manager",  # abstract base class type
        ],
        RayPlacementConfig: ["placement_groups"],  # contains Ray-specific types
    }

    def _is_allowed_type(self, annotation, model_cls: type,
                         field_name: str) -> tuple[bool, str]:
        """Check if a type annotation is allowed for user-facing config fields.

        Allowed:
        - Pydantic models (must inherit from StrictBaseModel)
        - Enums, primitives (str, int, float, bool, bytes, Path, type(None))
        - Union/Optional/List/Dict of allowed types
        Not allowed:
        - object, Any, bare containers (dict, list without type parameters)
        - dataclasses, non-Pydantic classes, Pydantic models not inheriting from StrictBaseModel

        Returns (is_allowed, reason) tuple.
        """
        # Check if this field is exempt (check class and all parent classes)
        for cls in model_cls.__mro__:
            if field_name in self._COMPATIBILITY_EXEMPT_FIELDS.get(cls, []):
                return True, "exempt"

        # Check explicitly blocked types
        if annotation is object:
            return False, "bare 'object' type (use a specific type or Pydantic model)"
        if annotation is Any:
            return False, "'Any' type (use a specific type or Pydantic model)"

        # Check for bare container types (missing type parameters)
        if annotation in (dict, list, tuple, set, frozenset):
            name = annotation.__name__
            return False, f"bare '{name}' type (use {name}[...] with specific type parameters)"

        # Check for dataclasses (should use Pydantic models instead)
        if isinstance(annotation, type) and is_dataclass(annotation):
            return False, f"class '{annotation.__name__}' is a dataclass (convert to a Pydantic StrictBaseModel instead)"

        # Check for regular classes that aren't Pydantic models, enums, or primitives
        _ALLOWED_CLASS_BASES = (BaseModel, Enum, str, int, float, bool, bytes,
                                Path, type(None))
        if isinstance(annotation, type) and not issubclass(
                annotation, _ALLOWED_CLASS_BASES):
            return False, f"class '{annotation.__name__}' is not a Pydantic model (convert to StrictBaseModel)"

        # Require user-facing Pydantic models to forbid extra fields. StrictBaseModel
        # enforces this; usage-local models (e.g. TelemetryConfig) may instead set
        # model_config extra="forbid" directly so they stay importable without the
        # heavy llmapi.utils dependency chain (which would otherwise pull torch/HF and
        # create a circular import via llm_args).
        if isinstance(annotation, type) and issubclass(annotation, BaseModel):
            is_strict = issubclass(annotation, StrictBaseModel)
            forbids_extra = annotation.model_config.get("extra") == "forbid"
            if not (is_strict or forbids_extra):
                return False, f"Pydantic model '{annotation.__name__}' does not forbid extra fields (inherit StrictBaseModel or set model_config extra='forbid')"

        # Recursively check generic type arguments for disallowed types
        origin = get_origin(annotation)
        if origin is not None:
            # Skip Literal types - their args are values, not types
            if origin is Literal:
                return True, "Literal type"

            # For Annotated types, only check the first arg (the actual type)
            # The rest are metadata (validators, Field info, etc.)
            if origin is Annotated:
                args = get_args(annotation)
                return self._is_allowed_type(args[0], model_cls, field_name)

            # For other generic types (Union, List, Dict, etc.), check all type args
            container_name = getattr(origin, "__name__", str(origin))
            for arg in get_args(annotation):
                if arg is type(None):
                    continue
                # Explicitly check for Any (it's a special form, not a type)
                if arg is Any:
                    return False, f"in {container_name}: 'Any' type (use a specific type)"
                # Skip non-type args (e.g., Callable parameter specs)
                if not isinstance(arg, type) and get_origin(arg) is None:
                    continue
                ok, reason = self._is_allowed_type(arg, model_cls, field_name)
                if not ok:
                    return False, f"in {container_name}: {reason}"

        return True, "allowed"

    def test_all_fields_have_descriptions(self):
        """Test that all fields in LlmArgs classes (including subfields) have descriptions."""
        violations = []

        for cls in _get_all_pydantic_models_from_llm_args():
            for field_name, field_info in cls.model_fields.items():
                if field_name.startswith("_"):
                    # Skip private / non user-facing fields
                    continue
                # Skip discriminator fields (single-value Literals)
                annotation = field_info.annotation
                if get_origin(annotation) is Literal and len(
                        get_args(annotation)) == 1:
                    continue
                if field_info.description is None or field_info.description.strip(
                ) == "":
                    violations.append(
                        f"{_get_qualified_name(cls)}.{field_name}: missing description"
                    )

        if violations:
            pytest.fail(
                "The following fields are missing descriptions:\n" +
                "\n".join(violations) +
                "\n\nPlease add a description to each by using Field(description=\"...\")."
            )

    def test_all_fields_have_allowed_types(self):
        """Test that all fields in LlmArgs classes have allowed types.

        Checks that fields (including subfields) have Pydantic-compatible
        types according to the logic in _is_allowed_type.
        """
        violations = []

        for cls in _get_all_pydantic_models_from_llm_args():
            for field_name, field_info in cls.model_fields.items():
                if field_name.startswith("_"):
                    # Skip private / non user-facing fields
                    continue
                is_compatible, reason = self._is_allowed_type(
                    field_info.annotation, cls, field_name)
                if not is_compatible:
                    violations.append(
                        f"{_get_qualified_name(cls)}.{field_name}: {reason}")

        if violations:
            pytest.fail(
                "The following user-facing fields have types that are not allowed:\n"
                + "\n".join(violations) +
                "\n\nPlease use Pydantic-compatible types (primitives, Pydantic models that inherit from StrictBaseModel, "
                "or other compatible types). If this is intentional, add the field "
                "to _COMPATIBILITY_EXEMPT_FIELDS.")

    # Methods that shouldn't be manually defined on Pydantic models
    # Keys are method names, values are suggestions for replacement
    _FORBIDDEN_METHODS = {
        "from_dict":
        "Construct the class directly from the dict instead, i.e. MyModel(**my_dict).",
        "from_kwargs":
        "Construct the class directly from the kwargs instead, i.e. MyModel(**kwargs).",
        "to_dict": "Use Pydantic's model_dump() instead.",
        "validate":
        "Use Pydantic's @field_validator or @model_validator instead.",
        "is_valid":
        "Use Pydantic's @field_validator or @model_validator instead.",
    }

    # Classes exempt from specific forbidden methods. Avoid adding to this list unless absolutely
    # necessary, e.g. if needed to preserve backward compatibility with external libraries
    # Keys are method names, values are sets of class names
    _FORBIDDEN_METHODS_EXEMPT_CLASSES = {
        "from_dict": {QuantConfig, LayerQuantConfig},
    }

    def test_no_manual_serialization_or_validation_methods(self):
        """Test that LlmArgs and all nested Pydantic models do not define manual serialization/validation methods."""
        violations = []

        for cls in _get_all_pydantic_models_from_llm_args():
            for method_name, suggestion in self._FORBIDDEN_METHODS.items():
                if method_name in cls.__dict__:
                    if cls in self._FORBIDDEN_METHODS_EXEMPT_CLASSES.get(
                            method_name, set()):
                        continue
                    violations.append(
                        f"{_get_qualified_name(cls)}.{method_name}(): {suggestion}"
                    )

        if violations:
            pytest.fail(
                "The following models define forbidden methods:\n" +
                "\n".join(violations) +
                "\n\nPydantic models should follow the recommendations above instead."
            )

    def test_no_mutable_default_values(self):
        """Test that LlmArgs and all nested Pydantic models do not use mutable default values directly."""
        violations = []

        for cls in _get_all_pydantic_models_from_llm_args():
            for field_name, field_info in cls.model_fields.items():
                if field_name.startswith("_"):
                    continue
                # Check if the default is a mutable type instance
                default = field_info.default
                if isinstance(default, (list, dict, set)):
                    type_name = type(default).__name__
                    violations.append(
                        f"{_get_qualified_name(cls)}.{field_name}: uses mutable default {type_name}. "
                        f"Use Field(default_factory={type_name}) instead.")

        if violations:
            pytest.fail(
                "The following fields use mutable default values:\n" +
                "\n".join(violations) +
                "\n\nMutable defaults are shared across instances and cause bugs. "
                "Use Field(default_factory=...) instead.")

    def test_no_custom_init_methods(self):
        """Test that LlmArgs and all nested Pydantic models do not define custom __init__ methods.

        Pydantic models should not override __init__ because:
        - It bypasses Pydantic's validation and type coercion
        - It can cause subtle bugs with model inheritance

        There are better alternatives for all common use cases:
        - For validation: use @field_validator or @model_validator
        - For post-validation initialization: use model_post_init()
        - For custom construction patterns: use classmethods (e.g. from_yaml())

        See: https://docs.pydantic.dev/latest/concepts/models/#defining-a-custom-__init__
        """
        violations = []

        for cls in _get_all_pydantic_models_from_llm_args():
            if "__init__" in cls.__dict__:
                violations.append(_get_qualified_name(cls))

        if violations:
            pytest.fail(
                "The following Pydantic models define custom __init__ methods:\n"
                + "\n".join(violations) +
                "\n\nThese should be replaced with alternatives like validators, model_post_init, or classmethods. See this test's docstring for more details."
            )


@pytest.mark.cpu_only
def test_kv_cache_compression_config_dispatches_by_algorithm():
    from tensorrt_llm.llmapi.llm_args import (
        ColdPageQuantizationCompressionConfig,
        TriAttentionKvCacheCompressionConfig)

    cold_config = TorchLlmArgs(
        model="/tmp/dummy_model",
        kv_cache_compression_config={
            "algorithm": "quantization_for_cold_page",
            "quant": "nvfp4",
        },
    ).kv_cache_compression_config

    assert isinstance(cold_config, ColdPageQuantizationCompressionConfig)
    assert cold_config.model_dump() == {
        "algorithm": "quantization_for_cold_page",
        "quant": "nvfp4",
        "skip_rope_quantization": False,
        "nvfp4_residual_dim": 64,
        "scale_checkpoint_path": None,
        "mixed_precision_first_n": 0,
        "mixed_precision_last_n": 0,
    }
    assert cold_config.mixed_precision_high_window is None
    assert not cold_config.changes_physical_kv_length
    assert cold_config.supports_block_reuse()
    assert cold_config.supports_speculative_decoding()

    cold_config_with_scales = TorchLlmArgs(
        model="/tmp/dummy_model",
        kv_cache_compression_config={
            "algorithm": "quantization_for_cold_page",
            "quant": "nvfp4",
            "scale_checkpoint_path": "/tmp/nvfp4-kv-scales",
        },
    ).kv_cache_compression_config
    assert isinstance(cold_config_with_scales,
                      ColdPageQuantizationCompressionConfig)
    assert cold_config_with_scales.scale_checkpoint_path == "/tmp/nvfp4-kv-scales"

    for options, expected in [
        ({
            "skip_rope_quantization": True
        }, (True, 64)),
        ({
            "nvfp4_residual_dim": 0
        }, (False, 0)),
    ]:
        config = TorchLlmArgs(
            model="/tmp/dummy_model",
            kv_cache_compression_config={
                "algorithm": "quantization_for_cold_page",
                **options
            },
        ).kv_cache_compression_config
        assert isinstance(config, ColdPageQuantizationCompressionConfig)
        assert (config.skip_rope_quantization,
                config.nvfp4_residual_dim) == expected
        assert ColdPageQuantizationCompressionConfig.model_validate_json(
            config.model_dump_json()) == config
    for option in ("skip_rope_quantization", "nvfp4_residual_dim"):
        with pytest.raises(ValidationError):
            TorchLlmArgs(
                model="/tmp/dummy_model",
                kv_cache_compression_config={
                    "algorithm": "quantization_for_cold_page",
                    option: "maybe"
                },
            )

    with pytest.raises(ValidationError):
        TorchLlmArgs(
            model="/tmp/dummy_model",
            kv_cache_compression_config={
                "algorithm": "quantization_for_cold_page",
                "quant": "fp8",
            },
        )

    cold_window = {
        "algorithm": "quantization_for_cold_page",
        "mixed_precision_first_n": 64,
        "mixed_precision_last_n": 256,
    }

    def cold(**overrides):
        kwargs = dict(
            model="/tmp/dummy_model",
            kv_cache_config=KvCacheConfig(use_kv_cache_manager_v2=True),
            kv_cache_compression_config=cold_window)
        return TorchLlmArgs(**{**kwargs, **overrides})

    assert cold().kv_cache_compression_config.mixed_precision_high_window == (
        64, 256)
    # The limits of mixed-precision KV, narrowed to the TRTLLM backend.
    for match, overrides in (
        ("use_kv_cache_manager_v2",
         dict(kv_cache_config=KvCacheConfig(use_kv_cache_manager_v2=False))),
        ("TRTLLM attention backend;", dict(attn_backend="VANILLA")),
        ("TRTLLM attention backend;", dict(attn_backend="FLASHINFER")),
        ("kv_cache_compression_config",
         dict(kv_cache_config=KvCacheConfig(use_kv_cache_manager_v2=True,
                                            dtype="mixed_nvfp4_fp8"))),
        ("fp8_ds_mla",
         dict(kv_cache_config=KvCacheConfig(use_kv_cache_manager_v2=True,
                                            dtype="fp8_ds_mla"))),
        ("sparse KV cache offload",
         dict(sparse_attention_config=DeepSeekSparseAttentionConfig(
             index_head_dim=128, enable_kv_cache_offload=True))),
        ("dynamic-tree",
         dict(
             speculative_config={
                 "decoding_type": "MTP",
                 "num_nextn_predict_layers": 1,
                 "max_draft_len": 1,
                 "use_dynamic_tree": True,
                 "dynamic_tree_max_topK": 2
             })),
    ):
        with pytest.raises(ValueError, match=match):
            cold(**overrides)
    cold(speculative_config={
        "decoding_type": "MTP",
        "num_nextn_predict_layers": 1
    })
    for sparse in (DeepSeekSparseAttentionConfig(index_head_dim=128),
                   DeepSeekV4SparseAttentionConfig(index_head_dim=128,
                                                   window_size=128,
                                                   compress_ratios=[1, 4])):
        cold(sparse_attention_config=sparse)
    # Plain cold-page compression keeps its unrestricted backend choice.
    TorchLlmArgs(
        model="/tmp/dummy_model",
        attn_backend="VANILLA",
        kv_cache_compression_config={"algorithm": "quantization_for_cold_page"})

    config_dict = yaml.safe_load("""
kv_cache_compression_config:
  algorithm: triattention
  budget: 32
  beta: 17
  eviction_mode: per_head
  normalize_scores: false
  calibration_path: /tmp/calibration.pt
""")

    config = TorchLlmArgs(model="/tmp/dummy_model",
                          **config_dict).kv_cache_compression_config

    assert isinstance(config, TriAttentionKvCacheCompressionConfig)
    assert config.budget == 32
    assert config.beta == 17
    assert config.eviction_mode == "per_head"
    assert config.normalize_scores is False
    assert config.changes_physical_kv_length
    assert config.supports_block_reuse()
    assert not config.supports_speculative_decoding()
    assert "changes_physical_kv_length" not in config.model_dump()


@pytest.mark.cpu_only
class TestSkipSoftmaxAttentionConfig:
    """Test LLM Skip Softmax Attention config behavior."""

    CHECKPOINT_SPARSE_ATTENTION_CONFIG: ClassVar[dict] = {
        "config_groups": {
            "group_0": {
                "algorithm": "skip_softmax",
                "threshold_scale_factor": {
                    "formula": "a * exp(b * target_sparsity)",
                    "prefill": {
                        "a": 100.0,
                        "b": 5.0
                    },
                    "decode": {
                        "a": 0.05,
                        "b": 10.0
                    },
                },
                "target_sparsity": {
                    "prefill": 0.5,
                    "decode": 0.3
                },
            },
        },
    }
    CHECKPOINT_CONFIG: ClassVar[dict] = {
        "sparse_attention_config": CHECKPOINT_SPARSE_ATTENTION_CONFIG,
    }

    @classmethod
    def _checkpoint_config(cls) -> dict:
        import copy

        return copy.deepcopy(cls.CHECKPOINT_CONFIG)

    @staticmethod
    def _thresholds(config: SkipSoftmaxAttentionConfig,
                    **kwargs) -> tuple[float, float]:
        sparse_params = config.to_sparse_params(**kwargs)
        return sparse_params.scheduler.resolve_thresholds()

    def test_python_api_parses_skip_softmax_config(self):
        args = TorchLlmArgs(
            model="/tmp/dummy_model",
            sparse_attention_config={
                "algorithm": "skip_softmax",
                "threshold_scale_factor": {
                    "prefill": 1000.0,
                    "decode": 500.0,
                },
            },
        )

        config = args.sparse_attention_config

        assert isinstance(config, SkipSoftmaxAttentionConfig)
        assert config.threshold_scale_factor == {
            "prefill": 1000.0,
            "decode": 500.0,
        }

    def test_yaml_api_parses_skip_softmax_config(self):
        config_dict = yaml.safe_load("""
sparse_attention_config:
  algorithm: skip_softmax
  target_sparsity:
    prefill: 0.5
    decode: 0.3
""")

        args = TorchLlmArgs(model="/tmp/dummy_model", **config_dict)

        config = args.sparse_attention_config
        assert isinstance(config, SkipSoftmaxAttentionConfig)
        assert config.target_sparsity == {
            "prefill": 0.5,
            "decode": 0.3,
        }

    def test_uses_spcompress_defaults_false(self):
        config = SkipSoftmaxAttentionConfig(threshold_scale_factor=1000.0)
        assert config.uses_spcompress is False
        sparse_params = config.to_sparse_params()
        assert sparse_params.uses_spcompress is False

    def test_uses_spcompress_plumbs_to_sparse_params(self):
        config = SkipSoftmaxAttentionConfig(threshold_scale_factor=1000.0,
                                            uses_spcompress=True)
        assert config.uses_spcompress is True
        sparse_params = config.to_sparse_params()
        assert sparse_params.uses_spcompress is True

    @pytest.mark.parametrize("target_sparsity", [-0.1, 1.1])
    def test_target_sparsity_scalar_must_be_in_unit_interval(
            self, target_sparsity):
        with pytest.raises(ValidationError, match="target_sparsity"):
            SkipSoftmaxAttentionConfig(target_sparsity=target_sparsity)

    @pytest.mark.parametrize("target_sparsity", [
        {
            "prefill": -0.1,
            "decode": 0.3,
        },
        {
            "prefill": 0.5,
            "decode": 1.1,
        },
    ])
    def test_target_sparsity_phase_values_must_be_in_unit_interval(
            self, target_sparsity):
        with pytest.raises(ValidationError, match="target_sparsity"):
            SkipSoftmaxAttentionConfig(target_sparsity=target_sparsity)

    def test_direct_threshold_scale_factor_scalar_does_not_need_checkpoint(
            self):
        config = SkipSoftmaxAttentionConfig(threshold_scale_factor=1000.0)

        prefill, decode = self._thresholds(config)

        assert prefill == pytest.approx(1000.0)
        assert decode == pytest.approx(1000.0)

    def test_direct_threshold_scale_factor_can_be_configured_per_phase(self):
        config = SkipSoftmaxAttentionConfig(threshold_scale_factor={
            "prefill": 1000.0,
            "decode": 500.0,
        })

        prefill, decode = self._thresholds(config)

        assert prefill == pytest.approx(1000.0)
        assert decode == pytest.approx(500.0)

    def test_target_sparsity_scalar_uses_checkpoint_formula_for_each_phase(
            self):
        config = SkipSoftmaxAttentionConfig(target_sparsity=0.3)

        prefill, decode = self._thresholds(
            config,
            checkpoint_config=self._checkpoint_config(),
        )

        assert prefill == pytest.approx(100.0 * math.exp(5.0 * 0.3))
        assert decode == pytest.approx(0.05 * math.exp(10.0 * 0.3))

    def test_target_sparsity_can_be_configured_per_phase(self):
        config = SkipSoftmaxAttentionConfig(target_sparsity={
            "prefill": 0.5,
            "decode": 0.3,
        })

        prefill, decode = self._thresholds(
            config,
            checkpoint_config=self._checkpoint_config(),
        )

        assert prefill == pytest.approx(100.0 * math.exp(5.0 * 0.5))
        assert decode == pytest.approx(0.05 * math.exp(10.0 * 0.3))

    def test_checkpoint_target_sparsity_default_is_used_when_user_omits_it(
            self):
        config = SkipSoftmaxAttentionConfig()

        prefill, decode = self._thresholds(
            config,
            checkpoint_config=self._checkpoint_config(),
        )

        assert prefill == pytest.approx(100.0 * math.exp(5.0 * 0.5))
        assert decode == pytest.approx(0.05 * math.exp(10.0 * 0.3))

    def test_checkpoint_formula_can_be_shared_by_prefill_and_decode(self):
        checkpoint_config = {
            "sparse_attention_config": {
                "config_groups": {
                    "group_0": {
                        "algorithm": "skip_softmax",
                        "threshold_scale_factor": {
                            "formula": "sqrt(a + target_sparsity)",
                            "a": 0.75,
                        },
                        "target_sparsity": 0.25,
                    },
                },
            },
        }
        config = SkipSoftmaxAttentionConfig()

        prefill, decode = self._thresholds(config,
                                           checkpoint_config=checkpoint_config)

        assert prefill == pytest.approx(1.0)
        assert decode == pytest.approx(1.0)

    def test_user_target_sparsity_overrides_checkpoint_default(self):
        config = SkipSoftmaxAttentionConfig(target_sparsity={
            "prefill": 0.2,
            "decode": 0.4,
        })

        prefill, decode = self._thresholds(
            config,
            checkpoint_config=self._checkpoint_config(),
        )

        assert prefill == pytest.approx(100.0 * math.exp(5.0 * 0.2))
        assert decode == pytest.approx(0.05 * math.exp(10.0 * 0.4))

    def test_threshold_scale_factor_wins_over_target_sparsity_without_checkpoint(
            self):
        config = SkipSoftmaxAttentionConfig(
            threshold_scale_factor={
                "prefill": 1000.0,
                "decode": 500.0,
            },
            target_sparsity=0.9,
        )

        prefill, decode = self._thresholds(config)

        assert prefill == pytest.approx(1000.0)
        assert decode == pytest.approx(500.0)

    def test_target_sparsity_requires_checkpoint_formula(self):
        config = SkipSoftmaxAttentionConfig(target_sparsity=0.5)

        with pytest.raises(ValueError, match="formula"):
            config.to_sparse_params(
                checkpoint_config={
                    "sparse_attention_config": {
                        "config_groups": {
                            "group_0": {
                                "algorithm": "skip_softmax",
                                "target_sparsity": 0.5,
                            },
                        },
                    },
                })

    def test_other_checkpoint_groups_do_not_affect_skip_softmax_group_selection(
            self):
        checkpoint_config = self._checkpoint_config()
        checkpoint_config["sparse_attention_config"]["config_groups"][
            "group_1"] = {
                "algorithm": "rocket",
                "prompt_budget": 2048,
            }
        config = SkipSoftmaxAttentionConfig(target_sparsity=0.5)

        prefill, _ = self._thresholds(config,
                                      checkpoint_config=checkpoint_config)

        assert prefill == pytest.approx(100.0 * math.exp(5.0 * 0.5))

    def test_checkpoint_ignore_patterns_disable_matching_module_name(self):
        checkpoint_config = self._checkpoint_config()
        group = checkpoint_config["sparse_attention_config"]["config_groups"][
            "group_0"]
        group["ignore"] = [
            "model.layers.0.self_attn",
            "model.layers.1.*",
        ]
        config = SkipSoftmaxAttentionConfig(threshold_scale_factor=1000.0)

        assert (config.to_sparse_params(
            module_name="model.layers.0.self_attn",
            checkpoint_config=checkpoint_config,
        ) is None)
        assert (config.to_sparse_params(
            module_name="model.layers.1.self_attn",
            checkpoint_config=checkpoint_config,
        ) is None)
        prefill, _ = self._thresholds(
            config,
            module_name="model.layers.2.self_attn",
            checkpoint_config=checkpoint_config,
        )
        assert prefill == pytest.approx(1000.0)

    def test_checkpoint_ignore_patterns_match_layer_idx_aliases(self):
        checkpoint_config = self._checkpoint_config()
        group = checkpoint_config["sparse_attention_config"]["config_groups"][
            "group_0"]
        group["ignore"] = ["model.layers.0.self_attn"]
        config = SkipSoftmaxAttentionConfig(threshold_scale_factor=1000.0)

        assert (config.to_sparse_params(
            layer_idx=0,
            checkpoint_config=checkpoint_config,
        ) is None)
        prefill, _ = self._thresholds(
            config,
            layer_idx=1,
            checkpoint_config=checkpoint_config,
        )
        assert prefill == pytest.approx(1000.0)

    def test_multiple_skip_softmax_checkpoint_groups_are_invalid(self):
        checkpoint_config = self._checkpoint_config()
        groups = checkpoint_config["sparse_attention_config"]["config_groups"]
        groups["group_1"] = {
            "algorithm": "rocket",
            "prompt_budget": 2048,
        }
        groups["group_2"] = dict(groups["group_0"])
        config = SkipSoftmaxAttentionConfig(target_sparsity=0.5)

        with pytest.raises(ValueError, match="multiple skip-softmax"):
            config.to_sparse_params(checkpoint_config=checkpoint_config)

    def test_ckpt_sparse_attention_config_can_be_passed_directly(self):
        config = SkipSoftmaxAttentionConfig(target_sparsity=0.5)

        prefill, _ = self._thresholds(
            config,
            ckpt_sparse_attention_config=self.
            CHECKPOINT_SPARSE_ATTENTION_CONFIG,
        )

        assert prefill == pytest.approx(100.0 * math.exp(5.0 * 0.5))


@pytest.mark.cpu_only
@pytest.mark.parametrize("config_cls", [
    llm_args_mod.DeepSeekSparseAttentionConfig,
    DeepSeekV4SparseAttentionConfig,
])
class TestSparseOffloadIndexerDefault:

    @pytest.mark.parametrize("enabled", [False, True])
    @pytest.mark.parametrize("requested", [None, False, True])
    def test_default_override_and_round_trip(
        self,
        config_cls: type[llm_args_mod.DeepSeekSparseAttentionConfig],
        enabled: bool,
        requested: bool | None,
    ) -> None:
        kwargs = {"enable_kv_cache_offload": enabled}
        if requested is not None:
            kwargs["use_cute_dsl_paged_mqa_logits"] = requested
        expected = True if requested is None else requested
        config = config_cls(**kwargs)

        for resolved in (
                config,
                config_cls.model_validate_json(config.model_dump_json()),
                config_cls.model_validate(
                    config.model_dump(exclude_unset=True)),
        ):
            assert resolved.use_cute_dsl_paged_mqa_logits is expected
            assert resolved.to_sparse_params(
            ).use_cute_dsl_paged_mqa_logits is expected
            assert resolved.to_sparse_metadata_params(
            ).use_cute_dsl_paged_mqa_logits is expected


@pytest.mark.cpu_only
class TestDeepSeekV4SparseAttentionConfig:

    def test_zero_compress_ratios_are_normalized(self):
        config = DeepSeekV4SparseAttentionConfig(compress_ratios=[0, 4, 128])

        assert config.compress_ratios == [1, 4, 128]

    def test_default_fp4_falls_back_to_fp8_before_blackwell(self, monkeypatch):
        monkeypatch.setattr(torch.cuda, "is_available", (lambda: True))
        monkeypatch.setattr("tensorrt_llm._utils.get_sm_version", lambda: 90)

        config = DeepSeekV4SparseAttentionConfig()

        assert config.indexer_k_dtype == "fp8"

    def test_explicit_fp4_is_rejected_before_blackwell(self, monkeypatch):
        monkeypatch.setattr(torch.cuda, "is_available", (lambda: True))
        monkeypatch.setattr("tensorrt_llm._utils.get_sm_version", lambda: 90)

        with pytest.raises(ValidationError, match="requires SM>=100"):
            DeepSeekV4SparseAttentionConfig(indexer_k_dtype="fp4")

    @pytest.mark.parametrize("enable_kv_cache_offload", [False, True])
    def test_lowers_to_deepseek_v4_sparse_params(self, enable_kv_cache_offload):
        config = DeepSeekV4SparseAttentionConfig(
            compress_ratios=[0, 4, 128],
            enable_kv_cache_offload=enable_kv_cache_offload)

        sparse_params = config.to_sparse_params()
        sparse_metadata_params = config.to_sparse_metadata_params()

        assert sparse_params.algorithm == "deepseek_v4"
        assert sparse_params.compress_ratios == [1, 4, 128]
        assert sparse_metadata_params.compress_ratios == [1, 4, 128]
        assert sparse_metadata_params.window_size == 128
        assert sparse_params.enable_kv_cache_offload is enable_kv_cache_offload
        assert sparse_metadata_params.enable_kv_cache_offload is enable_kv_cache_offload

    def test_kv_cache_offload_opt_in_round_trip(self):
        default_config = DeepSeekV4SparseAttentionConfig()
        assert default_config.enable_kv_cache_offload is False
        config = DeepSeekV4SparseAttentionConfig(enable_kv_cache_offload=True)

        restored = DeepSeekV4SparseAttentionConfig.model_validate_json(
            config.model_dump_json())

        assert restored.enable_kv_cache_offload is True

    def test_kv_cache_offload_requires_sparse_layer(self):
        with pytest.raises(ValidationError, match="ratio-4 attention layer"):
            DeepSeekV4SparseAttentionConfig(compress_ratios=[0, 128],
                                            enable_kv_cache_offload=True)

    @pytest.mark.parametrize("index_topk", [None, 0, -1])
    def test_kv_cache_offload_requires_positive_topk(self, index_topk):
        with pytest.raises(ValidationError, match="positive index_topk"):
            DeepSeekV4SparseAttentionConfig(index_topk=index_topk,
                                            enable_kv_cache_offload=True)

    def test_kv_cache_offload_size_defaults_round_trip(self):
        config = DeepSeekV4SparseAttentionConfig()

        assert config.kv_cache_offload_config == SparseKvCacheOffloadConfig()
        assert config.kv_cache_offload_config.gpu_cache_factor == 2.0
        assert config.kv_cache_offload_config.host_history_size is None
        assert config.get_kv_cache_offload_config() is None
        # Defaults stay valid when a dump passes every field back explicitly.
        DeepSeekV4SparseAttentionConfig(**config.model_dump())

    def test_kv_cache_offload_sizes_round_trip(self):
        config = DeepSeekV4SparseAttentionConfig(enable_kv_cache_offload=True,
                                                 kv_cache_offload_config={
                                                     "gpu_cache_factor": 3.0,
                                                     "host_history_size":
                                                     1 << 30
                                                 })

        restored = DeepSeekV4SparseAttentionConfig.model_validate_json(
            config.model_dump_json())

        assert restored.get_kv_cache_offload_config(
        ) == SparseKvCacheOffloadConfig(gpu_cache_factor=3.0,
                                        host_history_size=1 << 30)

    @pytest.mark.parametrize("field, value", [("gpu_cache_factor", 0.5),
                                              ("host_history_size", -1)])
    def test_kv_cache_offload_sizes_reject_out_of_range(self, field, value):
        with pytest.raises(ValidationError, match=field):
            SparseKvCacheOffloadConfig(**{field: value})

    @pytest.mark.parametrize("field, value", [("gpu_cache_factor", 3.0),
                                              ("host_history_size", 1 << 30)])
    def test_kv_cache_offload_sizes_require_offload(self, field, value):
        with pytest.raises(ValidationError,
                           match="requires enable_kv_cache_offload"):
            DeepSeekV4SparseAttentionConfig(
                kv_cache_offload_config={field: value})

    def test_only_offloading_configs_report_kv_cache_offload(self):
        assert llm_args_mod.DeepSeekSparseAttentionConfig(
        ).get_kv_cache_offload_config() is None
        assert SkipSoftmaxAttentionConfig().get_kv_cache_offload_config(
        ) is None
        config = DeepSeekV4SparseAttentionConfig(enable_kv_cache_offload=True)
        assert config.get_kv_cache_offload_config(
        ) is config.kv_cache_offload_config

    @pytest.mark.parametrize("compress_ratios", [[], [-1, 4, 128]])
    def test_invalid_compress_ratios_raise(self, compress_ratios):
        with pytest.raises(ValidationError, match="compress_ratios"):
            DeepSeekV4SparseAttentionConfig(compress_ratios=compress_ratios)


class TestEnableLowLatencyHostDispatch:

    def test_default_is_false(self):
        args = TorchLlmArgs(model="gpt2")
        assert args.enable_low_latency_host_dispatch is False

    @pytest.mark.parametrize("value", [True, False])
    def test_accepts_bool(self, value):
        args = TorchLlmArgs(model="gpt2",
                            enable_low_latency_host_dispatch=value)
        assert args.enable_low_latency_host_dispatch is value

    def test_yaml_round_trip(self):
        args = TorchLlmArgs(model="gpt2", enable_low_latency_host_dispatch=True)
        data = args.model_dump()
        assert data["enable_low_latency_host_dispatch"] is True
        restored = TorchLlmArgs(**data)
        assert restored.enable_low_latency_host_dispatch is True

    def test_rejects_non_bool(self):
        with pytest.raises(ValidationError):
            TorchLlmArgs(model="gpt2",
                         enable_low_latency_host_dispatch={"val": 1})


class _PreferPythonTransceiverModel:
    """Fake model class preferring Python transceiver and KV manager V2."""

    @classmethod
    def get_model_defaults(cls, llm_args):
        return {}

    @classmethod
    def get_preferred_kv_cache_manager_version(cls, pretrained_config=None):
        return "V2"

    @classmethod
    def get_preferred_transceiver_runtime(cls, pretrained_config=None):
        return "PYTHON"


class _ArchSensitiveTransceiverModel:
    """Fake shared implementation class with a per-checkpoint CPP opt-out."""

    @classmethod
    def get_model_defaults(cls, llm_args):
        return {}

    @classmethod
    def get_preferred_transceiver_runtime(cls, pretrained_config=None):
        architectures = getattr(pretrained_config, "architectures", None) or []
        if architectures and architectures[0] == "ModelAForCausalLM":
            return "CPP"
        return None


class _NoModelDefaults:

    @classmethod
    def get_model_defaults(cls, llm_args):
        return {}


class TestMambaSnapshotConfigResolution:

    @staticmethod
    def _load_config(monkeypatch, args, architecture):
        from unittest.mock import MagicMock

        from tensorrt_llm._torch.pyexecutor import \
            model_loader as model_loader_mod

        monkeypatch.setattr(
            model_loader_mod.AutoModelForCausalLM,
            "_resolve_class",
            (staticmethod(lambda config: _NoModelDefaults)),
        )
        fake_loader = MagicMock()
        fake_loader.load_config.return_value = _make_fake_snapshot_model_config(
            architecture)
        return model_loader_mod.ModelLoader.load_config_and_apply_defaults(
            "/tmp/dummy_model", args, (fake_loader))

    @staticmethod
    def _capture_warnings(monkeypatch):
        from tensorrt_llm._torch.pyexecutor import \
            model_loader as model_loader_mod

        messages = []
        monkeypatch.setattr(
            model_loader_mod.logger, "warning",
            (lambda message, *args: messages.append(message % args
                                                    if args else message)))
        return messages

    @pytest.mark.parametrize(
        ("kv_cache_config", "expected_reuse", "expected_warning"),
        [
            (KvCacheConfig(), False, False),
            (KvCacheConfig(enable_block_reuse=True), False, True),
            (
                KvCacheConfig(
                    mamba_state_config=MambaStateConfig(
                        periodic_snapshot_interval=64),
                    use_kv_cache_manager_v2=False,
                ),
                True,
                False,
            ),
            (
                KvCacheConfig(
                    mamba_state_config=MambaStateConfig(
                        additional_snapshot_offsets_from_end=[0]),
                    use_kv_cache_manager_v2=True,
                ),
                True,
                False,
            ),
            (
                KvCacheConfig(
                    block_reuse_config=BlockReuseConfig(
                        enable_branch_snapshot=True),
                    use_kv_cache_manager_v2=True,
                ),
                True,
                False,
            ),
            (
                KvCacheConfig(
                    block_reuse_config=BlockReuseConfig(
                        policy="per_conversation"),
                    mamba_state_config=MambaStateConfig(
                        periodic_snapshot_interval=64),
                    use_kv_cache_manager_v2=True,
                ),
                False,
                True,
            ),
        ],
        ids=[
            "none",
            "explicit-reuse",
            "periodic",
            "fixed",
            "branch-snapshot",
            "per-conversation-no-fixed",
        ],
    )
    def test_hybrid_snapshot_policy_controls_block_reuse(
        self,
        monkeypatch,
        kv_cache_config,
        expected_reuse,
        expected_warning,
    ):
        args = TorchLlmArgs(model="/tmp/dummy_model",
                            kv_cache_config=kv_cache_config)
        warnings = self._capture_warnings(monkeypatch)

        self._load_config(monkeypatch, args, "Qwen3NextForCausalLM")

        assert args.kv_cache_config.enable_block_reuse is expected_reuse
        assert bool(warnings) is expected_warning
        if expected_warning:
            assert any("no Mamba state snapshot policy" in w for w in warnings)

    def test_hybrid_fixed_snapshot_rejects_auto_resolved_v1(self, monkeypatch):
        from tensorrt_llm._torch.models.modeling_qwen3_next import \
            Qwen3NextForCausalLM
        from tensorrt_llm._torch.models.modeling_utils import \
            MODEL_CLASS_MAPPING

        class _RecurrentNoV2Preference(_NoModelDefaults):
            get_recurrent_state_spec = staticmethod(
                Qwen3NextForCausalLM.get_recurrent_state_spec)

        monkeypatch.setitem(MODEL_CLASS_MAPPING, "Qwen3NextForCausalLM",
                            _RecurrentNoV2Preference)
        args = TorchLlmArgs(
            model="/tmp/dummy_model",
            kv_cache_config=KvCacheConfig(
                mamba_state_config=MambaStateConfig(
                    additional_snapshot_offsets_from_start=[128]),
                use_kv_cache_manager_v2="auto",
            ),
        )

        with pytest.raises(
                ValueError,
                match="use_kv_cache_manager_v2=True after resolving"):
            self._load_config(monkeypatch, args, "Qwen3NextForCausalLM")

    @pytest.mark.parametrize(
        ("kv_cache_config", "override_to_v1", "expected_v2"),
        [
            (KvCacheConfig(), False, True),
            (
                KvCacheConfig(
                    mamba_state_config=MambaStateConfig(
                        additional_snapshot_offsets_from_end=[0]),
                    use_kv_cache_manager_v2="auto",
                ),
                True,
                False,
            ),
        ],
        ids=["default", "v1-auto-with-mamba-offsets"],
    )
    def test_non_hybrid_without_snapshot_policy_preserves_block_reuse(
            self, monkeypatch, kv_cache_config, override_to_v1, expected_v2):
        if override_to_v1:
            from tensorrt_llm._torch.models.modeling_utils import \
                MODEL_CLASS_MAPPING

            monkeypatch.setitem(MODEL_CLASS_MAPPING, "LlamaForCausalLM",
                                _NoModelDefaults)
        args = TorchLlmArgs(model="/tmp/dummy_model",
                            kv_cache_config=kv_cache_config)
        self._capture_warnings(monkeypatch)

        self._load_config(monkeypatch, args, "LlamaForCausalLM")

        assert args.kv_cache_config.use_kv_cache_manager_v2 is expected_v2
        assert args.kv_cache_config.enable_block_reuse is True

    def test_load_config_preserves_periodic_conversation_snapshots_for_opt_in_target(
            self, monkeypatch):
        from unittest.mock import MagicMock

        from tensorrt_llm._torch.pyexecutor import \
            model_loader as model_loader_mod

        class _OptInTarget:
            supports_periodic_conversation_snapshots = True

            @classmethod
            def get_model_defaults(cls, llm_args):
                return {}

        monkeypatch.setattr(
            model_loader_mod.AutoModelForCausalLM,
            "_resolve_class",
            staticmethod(lambda config: None),
        )
        monkeypatch.setattr(
            model_loader_mod,
            "get_registered_model_class",
            lambda arch: None,
        )
        monkeypatch.setattr(
            model_loader_mod,
            "modeling_v2_resolve",
            lambda config, llm_args: _OptInTarget,
        )
        fake_loader = MagicMock()
        fake_loader.load_config.return_value = _make_fake_snapshot_model_config(
            "Qwen3NextForCausalLM")

        args = TorchLlmArgs(
            model="/tmp/dummy_model",
            kv_cache_config=KvCacheConfig(
                block_reuse_config=BlockReuseConfig(policy="per_conversation",
                                                    drop_extended_turns=True),
                mamba_state_config=MambaStateConfig(
                    periodic_snapshot_interval=16384),
                use_kv_cache_manager_v2=True,
            ),
        )
        warnings = self._capture_warnings(monkeypatch)
        model_loader_mod.ModelLoader.load_config_and_apply_defaults(
            "/tmp/dummy_model", args, fake_loader)

        assert args.kv_cache_config.mamba_state_config.periodic_snapshot_interval == 16384
        assert args.kv_cache_config.enable_block_reuse is True
        assert warnings == []
        assert warnings == []


@pytest.mark.cpu_only
class TestTransceiverRuntimeAutoResolution:
    """Tests for the transceiver_runtime 'auto' selection mechanism."""

    def _disagg_args(self, backend="NIXL", **cfg_kwargs):
        cfg_kwargs.setdefault("transceiver_runtime", "auto")
        return TorchLlmArgs(
            model="/tmp/dummy_model",
            kv_cache_config=KvCacheConfig(use_kv_cache_manager_v2="auto"),
            cache_transceiver_config=CacheTransceiverConfig(backend=backend,
                                                            **cfg_kwargs),
        )

    def test_default_is_python(self):
        cfg = CacheTransceiverConfig(backend="NIXL")
        assert cfg.transceiver_runtime == "PYTHON"

    def test_auto_no_model_preference_defaults_to_python(self) -> None:
        """'auto' with no model preference resolves to the Python transceiver."""
        args = self._disagg_args()
        _resolve_transceiver_runtime_auto(args)
        assert args.cache_transceiver_config.transceiver_runtime == "PYTHON"

    def test_explicit_auto_adopts_model_preference(self):
        """An explicit 'auto' adopts the model preference."""
        args = self._disagg_args()
        _resolve_transceiver_runtime_auto(args, _PreferPythonTransceiverModel)
        assert args.cache_transceiver_config.transceiver_runtime == "PYTHON"

    @pytest.mark.parametrize("model_cls", [Gemma3ForCausalLM, LlamaForCausalLM])
    def test_llama_and_gemma_model_preferences_adopted(self, model_cls):
        """Llama and Gemma adopt Python when the runtime is left at auto."""
        args = self._disagg_args()
        assert args.cache_transceiver_config.transceiver_runtime == "auto"
        _resolve_transceiver_runtime_auto(args, model_cls)
        assert args.cache_transceiver_config.transceiver_runtime == "PYTHON"

    @pytest.mark.parametrize("explicit_runtime", ["CPP", "PYTHON", None])
    def test_explicit_value_not_overridden_by_model_preference(
            self, explicit_runtime):
        """User's explicit transceiver_runtime wins over the model preference."""
        args = self._disagg_args(transceiver_runtime=explicit_runtime)
        _resolve_transceiver_runtime_auto(args, _PreferPythonTransceiverModel)
        assert args.cache_transceiver_config.transceiver_runtime == explicit_runtime

    @pytest.mark.parametrize("backend", ["UCX", "MPI", "MOONCAKE"])
    def test_no_preference_incompatible_backend_falls_back_to_cpp(
            self, backend: str) -> None:
        """Without a model preference, non-NIXL backends fall back to C++."""
        args = self._disagg_args(backend=backend)
        _resolve_transceiver_runtime_auto(args)
        assert args.cache_transceiver_config.transceiver_runtime is None

    @pytest.mark.parametrize("backend", ["UCX", "MPI", "MOONCAKE"])
    def test_python_preference_incompatible_backend_is_preserved(
            self, backend: str) -> None:
        """A model preference is adopted verbatim, never rerouted.

        The incompatible backend then fails loudly at transceiver creation
        instead of silently running a runtime the model did not ask for.
        """
        args = self._disagg_args(backend=backend)
        _resolve_transceiver_runtime_auto(args, _PreferPythonTransceiverModel)
        assert args.cache_transceiver_config.transceiver_runtime == "PYTHON"

    def test_python_preference_unsupported_config_is_preserved(self) -> None:
        """Fallbacks apply only when the model expressed no preference."""
        args = self._disagg_args(kv_transfer_timeout_ms=None)
        _resolve_transceiver_runtime_auto(args, _PreferPythonTransceiverModel)
        assert args.cache_transceiver_config.transceiver_runtime == "PYTHON"

    def test_context_parallelism_does_not_gate_resolution(self) -> None:
        """Context parallelism is not a resolution-time gate.

        Ctx (cp=1) and gen (cp>1, e.g. helix) servers must resolve to the
        same runtime, and the Python transceiver supports helix CP.
        Non-helix CP fails loudly at transceiver creation instead.
        """
        args = TorchLlmArgs(
            model="/tmp/dummy_model",
            context_parallel_size=2,
            cp_config=CpConfig(cp_type="HELIX"),
            cache_transceiver_config=CacheTransceiverConfig(backend="NIXL"),
        )
        _resolve_transceiver_runtime_auto(args)
        assert args.cache_transceiver_config.transceiver_runtime == "PYTHON"

    def test_default_backend_resolves_to_nixl_and_adopts_preference(
            self, monkeypatch):
        for env_var in ("TRTLLM_USE_NIXL_KVCACHE", "TRTLLM_USE_UCX_KVCACHE",
                        "TRTLLM_USE_MOONCAKE_KVCACHE",
                        "TRTLLM_USE_MPI_KVCACHE"):
            monkeypatch.delenv(env_var, raising=False)
        args = self._disagg_args(backend="DEFAULT")
        _resolve_transceiver_runtime_auto(args, _PreferPythonTransceiverModel)
        assert args.cache_transceiver_config.transceiver_runtime == "PYTHON"
        # The resolver only peeks at the effective backend; the "DEFAULT"
        # sentinel is still resolved (with its warning) at transceiver
        # creation time.
        assert args.cache_transceiver_config.backend == "DEFAULT"

    @pytest.mark.parametrize(
        "backend_env",
        ["TRTLLM_USE_UCX_KVCACHE", "TRTLLM_USE_MPI_KVCACHE"],
    )
    def test_default_backend_env_override_keeps_preference(
            self, monkeypatch: pytest.MonkeyPatch, backend_env: str) -> None:
        """A model preference survives an incompatible DEFAULT env route.

        The runtime is adopted verbatim (creation fails loudly on the
        non-NIXL backend); the V2 manager preference is still downgraded
        because its gate requires PYTHON on NIXL.
        """
        for env_var in (
                "TRTLLM_USE_NIXL_KVCACHE",
                "TRTLLM_USE_UCX_KVCACHE",
                "TRTLLM_USE_MOONCAKE_KVCACHE",
                "TRTLLM_USE_MPI_KVCACHE",
        ):
            monkeypatch.delenv(env_var, raising=False)
        monkeypatch.setenv(backend_env, "1")
        args = self._disagg_args(backend="DEFAULT")

        _resolve_transceiver_runtime_auto(args, _PreferPythonTransceiverModel)
        _resolve_kv_cache_manager_v2_auto(args, _PreferPythonTransceiverModel)

        assert args.cache_transceiver_config.transceiver_runtime == "PYTHON"
        assert args.kv_cache_config.use_kv_cache_manager_v2 is False

    def test_disagg_disabled_is_noop(self):
        """Resolver never creates a config when cache_transceiver_config is None."""
        args = TorchLlmArgs(model="/tmp/dummy_model")
        assert args.cache_transceiver_config is None
        _resolve_transceiver_runtime_auto(args, _PreferPythonTransceiverModel)
        assert args.cache_transceiver_config is None

    def test_backend_none_is_noop(self):
        """A config without a backend (disagg off) is left untouched."""
        args = TorchLlmArgs(
            model="/tmp/dummy_model",
            cache_transceiver_config=CacheTransceiverConfig(),
        )
        _resolve_transceiver_runtime_auto(args, _PreferPythonTransceiverModel)
        assert args.cache_transceiver_config.backend is None
        assert args.cache_transceiver_config.transceiver_runtime == "PYTHON"

    def test_invalid_model_preference_raises(self):

        class _BadModel:

            @classmethod
            def get_preferred_transceiver_runtime(cls, pretrained_config=None):
                return "JAVA"

        args = self._disagg_args()
        with pytest.raises(ValueError, match="JAVA"):
            _resolve_transceiver_runtime_auto(args, _BadModel)

    def test_model_cpp_opt_out_respected(self) -> None:
        """A model returning 'CPP' opts out of the Python default."""

        class _CppOptOutModel:

            @classmethod
            def get_preferred_transceiver_runtime(cls,
                                                  pretrained_config: Any = None
                                                  ) -> Literal["CPP"]:
                return "CPP"

        args = self._disagg_args()
        _resolve_transceiver_runtime_auto(args, _CppOptOutModel)
        assert args.cache_transceiver_config.transceiver_runtime == "CPP"

    def test_infinite_kv_transfer_timeout_falls_back_to_cpp(self) -> None:
        """The Python transceiver requires a finite kv_transfer_timeout_ms."""
        args = self._disagg_args(kv_transfer_timeout_ms=None)
        _resolve_transceiver_runtime_auto(args)
        assert args.cache_transceiver_config.transceiver_runtime is None

    @pytest.mark.parametrize("disagg_enabled", [False, True])
    @pytest.mark.parametrize("transceiver_defaults", [
        {
            "transceiver_runtime": "PYTHON"
        },
        {
            "max_tokens_in_buffer": 4096
        },
        {
            "backend": "NIXL"
        },
    ])
    def test_model_defaults_reject_cache_transceiver_config(
            self, disagg_enabled, transceiver_defaults):
        """get_model_defaults must never carry cache_transceiver_config.

        The deep-merge could materialize a config in aggregated mode or
        silently enable a disabled one; the runtime preference belongs to
        get_preferred_transceiver_runtime().
        """
        args = (self._disagg_args() if disagg_enabled else TorchLlmArgs(
            model="/tmp/dummy_model"))
        with pytest.raises(ValueError, match="cache_transceiver_config"):
            apply_model_defaults_to_llm_args(
                args, {"cache_transceiver_config": transceiver_defaults})
        if not disagg_enabled:
            assert args.cache_transceiver_config is None

    def test_model_defaults_reject_transceiver_config_object_form(self):
        """A Pydantic object value must not bypass the guard either."""
        args = TorchLlmArgs(model="/tmp/dummy_model")
        with pytest.raises(ValueError, match="cache_transceiver_config"):
            apply_model_defaults_to_llm_args(
                args, {
                    "cache_transceiver_config":
                    CacheTransceiverConfig(backend="NIXL",
                                           transceiver_runtime="PYTHON")
                })
        assert args.cache_transceiver_config is None

    def test_model_loader_resolves_auto_without_checkpoint_loader(self):
        """The checkpoint_loader=None early return must still resolve 'auto'."""
        from tensorrt_llm._torch.pyexecutor.model_loader import ModelLoader
        args = self._disagg_args()
        ModelLoader.load_config_and_apply_defaults("/tmp/dummy_model", args,
                                                   None)
        assert args.cache_transceiver_config.transceiver_runtime == "PYTHON"
        assert args.kv_cache_config.use_kv_cache_manager_v2 is False

    @staticmethod
    def _fake_checkpoint_loader(architectures):
        from unittest.mock import MagicMock
        fake_loader = MagicMock()
        fake_config = MagicMock()
        fake_config.pretrained_config.architectures = architectures
        fake_loader.load_config.return_value = fake_config
        return fake_loader

    def test_model_loader_full_chain_adopts_model_preference(self, monkeypatch):
        """End-to-end: load config -> resolve model class -> adopt preference."""
        from tensorrt_llm._torch.pyexecutor import \
            model_loader as model_loader_mod

        monkeypatch.setattr(
            model_loader_mod.AutoModelForCausalLM, "_resolve_class",
            (staticmethod(lambda config: _PreferPythonTransceiverModel)))
        fake_loader = self._fake_checkpoint_loader(["NotInMappingForCausalLM"])

        args = self._disagg_args()
        model_loader_mod.ModelLoader.load_config_and_apply_defaults(
            "/tmp/dummy_model", args, fake_loader)
        assert args.cache_transceiver_config.transceiver_runtime == "PYTHON"
        assert args.kv_cache_config.use_kv_cache_manager_v2 is True

    def test_model_loader_applies_defaults_from_architecture_override(
            self, monkeypatch):
        """Early config loading must include model_kwargs for class defaults."""
        from tensorrt_llm._torch.pyexecutor import \
            model_loader as model_loader_mod

        class _PreferFlashinferModel:

            @classmethod
            def get_model_defaults(cls, llm_args):
                return {"attn_backend": "FLASHINFER"}

        monkeypatch.setattr(
            model_loader_mod.AutoModelForCausalLM, "_resolve_class",
            (staticmethod(lambda config: _PreferFlashinferModel)))
        fake_loader = self._fake_checkpoint_loader(["PplxDeciderForDecision"])
        model_kwargs = {"architectures": ["PplxDeciderForDecision"]}
        args = TorchLlmArgs(model="/tmp/dummy_model", model_kwargs=model_kwargs)

        model_loader_mod.ModelLoader.load_config_and_apply_defaults(
            "/tmp/dummy_model", args, fake_loader)

        assert fake_loader.load_config.call_args.kwargs[
            "model_kwargs"] == model_kwargs
        assert args.attn_backend == "FLASHINFER"

    @pytest.mark.parametrize("arch,expected", [
        ("ModelAForCausalLM", "CPP"),
        ("ModelBForCausalLM", "PYTHON"),
    ])
    def test_shared_class_differentiates_per_architecture(
            self, monkeypatch: pytest.MonkeyPatch, arch: str,
            expected: str) -> None:
        """Shared implementation classes differentiate per checkpoint.

        The preference hook receives pretrained_config so one implementation
        class can opt a specific architecture out to 'CPP' while checkpoints
        without an opt-out follow the global Python default.
        """
        from tensorrt_llm._torch.pyexecutor import \
            model_loader as model_loader_mod

        monkeypatch.setattr(
            model_loader_mod.AutoModelForCausalLM, "_resolve_class",
            (staticmethod(lambda config: _ArchSensitiveTransceiverModel)))
        fake_loader = self._fake_checkpoint_loader([arch])

        args = self._disagg_args()
        model_loader_mod.ModelLoader.load_config_and_apply_defaults(
            "/tmp/dummy_model", args, fake_loader)
        assert args.cache_transceiver_config.transceiver_runtime == expected

    def test_mtp_execution_class_rewrite_keeps_target_preference(
            self, monkeypatch):
        """The MTP execution-class rewrite keeps the target's preference.

        _resolve_class may return an execution class (MTP draft); the
        preference must still follow the checkpoint's original architecture
        via MODEL_CLASS_MAPPING.
        """
        from tensorrt_llm._torch.models.modeling_utils import \
            MODEL_CLASS_MAPPING
        from tensorrt_llm._torch.pyexecutor import \
            model_loader as model_loader_mod

        class _MtpDraftExecutionModel:

            @classmethod
            def get_model_defaults(cls, llm_args):
                return {}

            @classmethod
            def get_preferred_transceiver_runtime(cls, pretrained_config=None):
                return None

        monkeypatch.setitem(MODEL_CLASS_MAPPING, "FakeTargetForCausalLM",
                            _PreferPythonTransceiverModel)
        monkeypatch.setattr(
            model_loader_mod.AutoModelForCausalLM, "_resolve_class",
            (staticmethod(lambda config: _MtpDraftExecutionModel)))
        fake_loader = self._fake_checkpoint_loader(["FakeTargetForCausalLM"])

        args = self._disagg_args()
        model_loader_mod.ModelLoader.load_config_and_apply_defaults(
            "/tmp/dummy_model", args, fake_loader)
        assert args.cache_transceiver_config.transceiver_runtime == "PYTHON"
        assert args.kv_cache_config.use_kv_cache_manager_v2 is True

    def test_model_loader_full_chain_aggregated_stays_none(self, monkeypatch):
        """Full chain in aggregated mode: no transceiver config appears."""
        from tensorrt_llm._torch.pyexecutor import \
            model_loader as model_loader_mod

        monkeypatch.setattr(
            model_loader_mod.AutoModelForCausalLM, "_resolve_class",
            (staticmethod(lambda config: _PreferPythonTransceiverModel)))
        fake_loader = self._fake_checkpoint_loader(["NotInMappingForCausalLM"])

        args = TorchLlmArgs(model="/tmp/dummy_model")
        model_loader_mod.ModelLoader.load_config_and_apply_defaults(
            "/tmp/dummy_model", args, fake_loader)
        assert args.cache_transceiver_config is None

    def test_resolve_default_backend_env_priority(self, monkeypatch):
        env_vars = ("TRTLLM_USE_NIXL_KVCACHE", "TRTLLM_USE_UCX_KVCACHE",
                    "TRTLLM_USE_MOONCAKE_KVCACHE", "TRTLLM_USE_MPI_KVCACHE")
        for env_var in env_vars:
            monkeypatch.delenv(env_var, raising=False)
        cfg = CacheTransceiverConfig(backend="DEFAULT")

        # No env var set: NIXL fallback.
        assert cfg._resolve_default_backend() == ("NIXL", None)
        # Each env var alone, then stacked in reverse priority order: the
        # higher-priority variable must win.
        monkeypatch.setenv("TRTLLM_USE_MPI_KVCACHE", "1")
        assert cfg._resolve_default_backend() == ("MPI",
                                                  "TRTLLM_USE_MPI_KVCACHE")
        monkeypatch.setenv("TRTLLM_USE_MOONCAKE_KVCACHE", "1")
        assert cfg._resolve_default_backend()[0] == "MOONCAKE"
        monkeypatch.setenv("TRTLLM_USE_UCX_KVCACHE", "1")
        assert cfg._resolve_default_backend()[0] == "UCX"
        monkeypatch.setenv("TRTLLM_USE_NIXL_KVCACHE", "1")
        assert cfg._resolve_default_backend()[0] == "NIXL"
        # An explicit backend bypasses the env vars entirely.
        assert CacheTransceiverConfig(
            backend="UCX")._resolve_default_backend() == ("UCX", None)


class TestDeepseekRuntimePreferences:
    """DeepSeek KV-cache manager and transceiver preferences.

    DeepseekV3ForCausalLM, DeepseekV32ForCausalLM, and GlmMoeDsaForCausalLM
    prefer the Python KV-cache transceiver.
    """

    @staticmethod
    def _pretrained_config(architectures, model_type):
        from transformers import PretrainedConfig
        cfg = PretrainedConfig(architectures=architectures)
        cfg.model_type = model_type
        return cfg

    @pytest.mark.parametrize("architectures,model_type", [
        (["GlmMoeDsaForCausalLM"], "glm_moe_dsa"),
        (["DeepseekV3ForCausalLM"], "deepseek_v3"),
        (["DeepseekV32ForCausalLM"], "deepseek_v32"),
    ])
    def test_preference_per_architecture(self, architectures: list[str],
                                         model_type: str) -> None:
        from tensorrt_llm._torch.models.modeling_utils import \
            get_registered_model_class
        cfg = self._pretrained_config(architectures, model_type)
        model_cls = get_registered_model_class(architectures[0])
        assert model_cls is not None
        assert model_cls.get_preferred_transceiver_runtime(cfg) == "PYTHON"

    def test_glm_uses_independent_model_flavor(self) -> None:
        """GLM can evolve independently from its DeepSeek implementation base."""
        from tensorrt_llm._torch.models.modeling_deepseekv3 import (
            DeepseekV3ForCausalLM, GlmMoeDsaForCausalLM)
        from tensorrt_llm._torch.models.modeling_utils import \
            get_registered_model_class

        assert get_registered_model_class(
            "DeepseekV3ForCausalLM") is DeepseekV3ForCausalLM
        assert get_registered_model_class(
            "GlmMoeDsaForCausalLM") is GlmMoeDsaForCausalLM
        assert issubclass(GlmMoeDsaForCausalLM, DeepseekV3ForCausalLM)

    def test_prefers_python_without_config(self) -> None:
        """Preference is unconditional without a pretrained config."""
        from tensorrt_llm._torch.models.modeling_deepseekv3 import \
            DeepseekV3ForCausalLM
        assert DeepseekV3ForCausalLM.get_preferred_transceiver_runtime(
        ) == "PYTHON"

    def test_deepseek_resolves_auto_to_python_on_nixl(self) -> None:
        """DeepseekV3ForCausalLM on NIXL adopts the Python transceiver from 'auto'."""
        from tensorrt_llm._torch.models.modeling_deepseekv3 import \
            DeepseekV3ForCausalLM
        args = TorchLlmArgs(
            model="/tmp/dummy_model",
            cache_transceiver_config=CacheTransceiverConfig(
                backend="NIXL", transceiver_runtime="auto"),
        )
        cfg = self._pretrained_config(["DeepseekV3ForCausalLM"], "deepseek_v3")
        _resolve_transceiver_runtime_auto(args, DeepseekV3ForCausalLM, cfg)
        assert args.cache_transceiver_config.transceiver_runtime == "PYTHON"


class TestDSparkConfidenceScheduling:
    """Config surface for DSpark confidence-scheduled verification."""

    def _cfg(self, **kw):
        from tensorrt_llm.llmapi.llm_args import DSparkDecodingConfig
        kw.setdefault("max_draft_len", 5)
        return DSparkDecodingConfig(**kw)

    def _scheduled(self, **kw):
        """Scheduling on with the required cost table."""
        kw["enable_confidence_scheduling"] = True
        kw.setdefault("confidence_cost_table_path", "/tmp/costs.json")
        return self._cfg(**kw)

    def test_defaults_are_off(self):
        c = self._cfg()
        assert c.enable_confidence_scheduling is False
        assert c.confidence_min_predicted_gain == pytest.approx(0.04)
        assert c.enable_fused_confidence_scheduler is True

    def test_device_reranking_can_be_turned_off(self):
        c = self._scheduled(enable_fused_confidence_scheduler=False)
        assert c.enable_confidence_scheduling is True
        assert c.enable_fused_confidence_scheduler is False

    @pytest.mark.parametrize("disable_overlap_scheduler", [False, True])
    def test_device_reranking_needs_the_overlap_scheduler(
            self, disable_overlap_scheduler):
        from tensorrt_llm._torch.pyexecutor.py_executor_creator import \
            _rank_dspark_on_host_without_overlap
        c = self._scheduled()
        _rank_dspark_on_host_without_overlap(c, disable_overlap_scheduler)
        assert c.enable_fused_confidence_scheduler is (
            not disable_overlap_scheduler)

    def test_confidence_paths_are_ignored_when_scheduling_is_off(self):
        # A static config copied from a dynamic one keeps working.
        c = self._cfg(confidence_cost_table_path="/tmp/costs.json",
                      confidence_calibration_path="/tmp/calibration.json")
        assert c.enable_confidence_scheduling is False

    def test_scheduling_requires_a_cost_table(self):
        with pytest.raises(ValueError, match="confidence_cost_table_path"):
            self._cfg(enable_confidence_scheduling=True)

    def test_min_predicted_gain_must_be_non_negative(self):
        with pytest.raises(ValidationError,
                           match="confidence_min_predicted_gain"):
            self._scheduled(confidence_min_predicted_gain=-0.01)

    @pytest.mark.parametrize("kw", [
        {
            "draft_len_schedule": {
                4: 5,
                8: 2
            }
        },
        {
            "max_concurrency": 8
        },
    ])
    def test_scheduling_excludes_a_draft_len_schedule(self, kw):
        with pytest.raises(ValueError,
                           match="draft_len_schedule or max_concurrency"):
            self._scheduled(**kw)

    def test_draft_len_schedule_is_accepted_without_scheduling(self):
        c = self._cfg(draft_len_schedule={8: 2, 4: 5})
        assert c.draft_len_schedule == {4: 5, 8: 2}

    @pytest.mark.parametrize("field", [
        "validate_confidence_artifact_freshness",
        "confidence_sps_live_fingerprint_path",
        "confidence_admission_receipt_path",
        "confidence_admission_receipt_sha256",
        "confidence_verify_len_tiers",
    ])
    def test_removed_fields_are_rejected(self, field):
        with pytest.raises(ValidationError, match=field):
            self._scheduled(**{field: None})

    def test_physical_k1_resolves_confidence_scheduling_to_static(self):
        c = self._scheduled(
            max_draft_len=1,
            confidence_calibration_path="/tmp/calibration.json",
        )

        assert c.enable_confidence_scheduling is False

    def test_physical_k1_needs_no_confidence_artifacts(self):
        c = self._cfg(max_draft_len=1, enable_confidence_scheduling=True)

        assert c.enable_confidence_scheduling is False
        assert c.max_total_draft_tokens == 1
        assert c.tokens_per_gen_step == 2

    def test_physical_k1_remains_valid_when_scheduling_is_off(self):
        c = self._cfg(max_draft_len=1)
        assert c.enable_confidence_scheduling is False
        assert c.max_draft_len == 1
        assert c.max_total_draft_tokens == 1
        assert c.tokens_per_gen_step == 2

    @staticmethod
    def _environment(**overrides):
        values = dict(
            cuda_graph_config=SimpleNamespace(enable_padding=True),
            moe_config=SimpleNamespace(load_balancer=None),
            speculative_config=SimpleNamespace(
                draft_is_embedded_in_target=True),
            guided_decoding_backend=None,
            enable_lora=False,
            lora_config=None,
            enable_locality_domains=False,
            sparse_attention_config=None,
            pipeline_parallel_size=1,
            context_parallel_size=1,
        )
        values.update(overrides)
        return SimpleNamespace(**values)

    def test_confidence_environment_accepts_standalone_dspark(self):
        # Whether the target is validated for it is the model loader's check.
        environment = self._environment(speculative_config=SimpleNamespace(
            draft_is_embedded_in_target=False))
        TorchLlmArgs._validate_dspark_confidence_environment(environment)

    @pytest.mark.parametrize(
        ("overrides", "message"),
        [
            ({
                "cuda_graph_config": None
            }, "requires cuda_graph_config"),
            (
                {
                    "cuda_graph_config": SimpleNamespace(enable_padding=False)
                },
                "enable_padding=True",
            ),
            ({
                "guided_decoding_backend": "xgrammar"
            }, "guided decoding"),
            ({
                "enable_lora": True
            }, "does not yet support LoRA"),
            ({
                "enable_locality_domains": True
            }, "does not yet support locality domains"),
            ({
                "pipeline_parallel_size": 2
            }, "does not yet support pipeline parallelism"),
            ({
                "context_parallel_size": 2
            }, "context_parallel_size=1"),
            (
                {
                    "moe_config":
                    SimpleNamespace(load_balancer=SimpleNamespace(
                        mode="per_layer_dynamic"))
                },
                "per-layer dynamic EPLB",
            ),
            (
                {
                    "sparse_attention_config":
                    SimpleNamespace(
                        enable_heuristic_topk=True,
                        use_cute_dsl_topk=False,
                        use_cute_dsl_paged_mqa_logits=False,
                    )
                },
                "enable_heuristic_topk",
            ),
            (
                {
                    "sparse_attention_config":
                    SimpleNamespace(
                        enable_heuristic_topk=False,
                        use_cute_dsl_topk=True,
                        use_cute_dsl_paged_mqa_logits=False,
                    )
                },
                "use_cute_dsl_topk",
            ),
            (
                {
                    "speculative_config":
                    SimpleNamespace(draft_is_embedded_in_target=True,
                                    acceptance_rate_window_size=16,
                                    acceptance_rate_threshold=0.3)
                },
                "acceptance-rate gate",
            ),
        ],
    )
    def test_confidence_environment_rejects_unsupported_runtime_combinations(
            self, overrides, message):
        environment = self._environment(**overrides)
        with pytest.raises(ValueError, match=message):
            TorchLlmArgs._validate_dspark_confidence_environment(environment)

    @pytest.mark.parametrize("mode", [None, "standard"])
    def test_confidence_environment_accepts_padded_cuda_graphs(self, mode):
        load_balancer = None if mode is None else SimpleNamespace(mode=mode)
        TorchLlmArgs._validate_dspark_confidence_environment(
            self._environment(moe_config=SimpleNamespace(
                load_balancer=load_balancer)))


@pytest.mark.cpu_only
class TestServeGracefulShutdownTimeout:
    """serve_graceful_shutdown_timeout_s."""

    def test_the_default_waits_for_every_handler(self) -> None:
        args = TorchLlmArgs(model="/tmp/dummy_model")
        assert args.serve_graceful_shutdown_timeout_s is None

    @pytest.mark.parametrize("timeout,accepted", [(30, True), (0, False),
                                                  (-1, False)])
    def test_the_graceful_shutdown_timeout_is_positive(self, timeout: int,
                                                       accepted: bool) -> None:
        if accepted:
            args = TorchLlmArgs(model="/tmp/dummy_model",
                                serve_graceful_shutdown_timeout_s=timeout)
            assert args.serve_graceful_shutdown_timeout_s == timeout
            return
        with pytest.raises(ValidationError,
                           match="serve_graceful_shutdown_timeout_s"):
            TorchLlmArgs(model="/tmp/dummy_model",
                         serve_graceful_shutdown_timeout_s=timeout)


@pytest.mark.cpu_only
class TestDwdpConfigModes:
    """DwdpConfig: expert DWDP, dense DWDP or both, and the settings that fit the choice."""

    def test_the_defaults_keep_expert_dwdp_alone(self) -> None:
        config = DwdpConfig()
        assert (config.enable_experts, config.enable_dense,
                config.copy_mode) == (True, False, None)

    @pytest.mark.parametrize("fields", [
        dict(enable_dense=True),
        dict(enable_experts=False, enable_dense=True),
        dict(enable_experts=False, enable_dense=True, copy_mode="gather"),
        dict(contention_opt=True, copy_mode="batched"),
        dict(copy_mode="gather", gather_kernel="tma"),
        dict(enable_experts=False,
             enable_dense=True,
             copy_mode="gather",
             gather_kernel="register"),
    ],
                             ids=[
                                 "expert+dense", "dense-only",
                                 "dense-only-gather", "contention-opt-batched",
                                 "gather-tma", "dense-only-gather-register"
                             ])
    def test_accepted_combinations(self, fields: dict) -> None:
        DwdpConfig(**fields)

    def test_nothing_to_distribute_is_rejected(self) -> None:
        with pytest.raises(ValidationError,
                           match="enable_experts and enable_dense are both"):
            DwdpConfig(enable_experts=False)

    @pytest.mark.parametrize("fields", [
        dict(dwdp_size=4),
        dict(num_groups=2),
        dict(num_experts_per_worker=8, num_prefetch_experts=8),
        dict(contention_opt=True),
        dict(num_prefetch_slots=3),
    ],
                             ids=lambda fields: ",".join(fields))
    def test_expert_fields_need_expert_dwdp(self, fields: dict) -> None:
        """Without expert DWDP the expert fields keep their defaults."""
        with pytest.raises(
                ValidationError,
                match=f"{next(iter(fields))}=.* configure expert DWDP, but "
                "enable_experts=False turns it off"):
            DwdpConfig(enable_experts=False, enable_dense=True, **fields)

    @pytest.mark.parametrize("copy_mode", ["per_slice", "gather"])
    def test_contention_opt_needs_batched_copies(self, copy_mode: str) -> None:
        with pytest.raises(ValidationError,
                           match="contention_opt=True selects batched copies"):
            DwdpConfig(contention_opt=True, copy_mode=copy_mode)

    def test_copy_mode_takes_the_three_transfers_only(self) -> None:
        with pytest.raises(ValidationError, match="copy_mode"):
            DwdpConfig(copy_mode="fast")

    @pytest.mark.parametrize("copy_mode", [None, "per_slice", "batched"])
    def test_gather_kernel_needs_the_gather(self,
                                            copy_mode: str | None) -> None:
        with pytest.raises(ValidationError,
                           match="gather_kernel selects the kernel of the SM "
                           f"gather, but copy_mode={copy_mode!r}"):
            DwdpConfig(copy_mode=copy_mode, gather_kernel="tma")

    def test_gather_kernel_takes_register_or_tma_only(self) -> None:
        with pytest.raises(ValidationError, match="gather_kernel"):
            DwdpConfig(copy_mode="gather", gather_kernel="fast")


_DWDP_EXPERT = dict(dwdp_size=16)
_DWDP_ATTACHED = dict(dwdp_size=16, enable_dense=True)
_DWDP_STANDALONE = dict(enable_experts=False, enable_dense=True)
_ATTENTION_DP = dict(tensor_parallel_size=16, enable_attention_dp=True)


@pytest.mark.cpu_only
class TestDwdpLaunch:
    """TorchLlmArgs.validate_dwdp_launch: what DWDP rules out in the arguments.

    Expert DWDP needs a DWDP group of complete model replicas without CUDA
    graphs; dense DWDP runs attached to it (tensor parallel size 1, the overlap
    scheduler off) or standalone on an attention-DP instance, and needs eager
    execution without the features it rules out.
    """

    @staticmethod
    def _check(dwdp: dict, **fields: Any) -> None:
        """Run the validator alone on a launch's arguments, applied unvalidated."""
        args = TorchLlmArgs(model="/tmp/dummy_model",
                            skip_tokenizer_init=True,
                            cuda_graph_config=None,
                            disable_overlap_scheduler=True)
        args.model_copy(update={
            "dwdp_config": DwdpConfig(**dwdp),
            **fields
        }).validate_dwdp_launch()

    def test_building_the_arguments_runs_it(self) -> None:
        """CUDA graphs, on by default, refuse DWDP when the arguments are built."""
        with pytest.raises(ValidationError,
                           match="DWDP does not support CUDA graphs"):
            TorchLlmArgs(model="/tmp/dummy_model",
                         skip_tokenizer_init=True,
                         dwdp_config=DwdpConfig(**_DWDP_ATTACHED))

    @pytest.mark.parametrize(
        ("dwdp", "fields"), [
            (_DWDP_EXPERT, {}),
            (_DWDP_EXPERT, _ATTENTION_DP),
            (_DWDP_EXPERT, dict(disable_overlap_scheduler=False)),
            (_DWDP_ATTACHED, {}),
            (_DWDP_STANDALONE, _ATTENTION_DP),
            (_DWDP_STANDALONE,
             dict(**_ATTENTION_DP, disable_overlap_scheduler=False)),
            (_DWDP_STANDALONE,
             dict(context_parallel_size=8,
                  cp_config=CpConfig(cp_type=CpType.ULYSSES),
                  disable_overlap_scheduler=False)),
            (_DWDP_STANDALONE,
             dict(context_parallel_size=8,
                  cp_config=CpConfig(cp_type=CpType.ULYSSES),
                  disable_overlap_scheduler=False,
                  speculative_config=DSparkDecodingConfig(
                      max_draft_len=4, context_kv_only=True))),
        ],
        ids=[
            "expert", "expert-attention_dp", "expert-overlap_scheduler",
            "attached", "standalone", "standalone-overlap_scheduler",
            "standalone-ulysses", "standalone-ulysses-dspark-context-kv-only"
        ])
    def test_accepted_launches(self, dwdp: dict, fields: dict) -> None:
        self._check(dwdp, **fields)

    @pytest.mark.parametrize(("dwdp", "fields", "error"), [
        (dict(dwdp_size=1), {}, "DWDP requires dwdp_size > 1, got 1."),
        (dict(dwdp_size=1,
              enable_dense=True), {}, "DWDP requires dwdp_size > 1, got 1."),
        (_DWDP_EXPERT, dict(pipeline_parallel_size=2),
         "pipeline and context parallelism are not supported"),
        (_DWDP_EXPERT, dict(context_parallel_size=2),
         "pipeline and context parallelism are not supported"),
        (_DWDP_EXPERT, dict(tensor_parallel_size=2),
         "use tensor_parallel_size=1 (disaggregated context worker) or "
         "enable_attention_dp=True (aggregated serving)"),
        (_DWDP_EXPERT, dict(cuda_graph_config=CudaGraphConfig()),
         "DWDP does not support CUDA graphs"),
    ],
                             ids=[
                                 "dwdp_size", "attached-dwdp_size",
                                 "pipeline_parallel", "context_parallel",
                                 "tensor_parallel", "cuda_graphs"
                             ])
    def test_expert_dwdp_needs_whole_replicas_without_cuda_graphs(
            self, dwdp: dict, fields: dict, error: str) -> None:
        with pytest.raises(ValueError, match=re.escape(error)):
            self._check(dwdp, **fields)

    @pytest.mark.parametrize(("dwdp", "fields", "error"), [
        (_DWDP_ATTACHED, _ATTENTION_DP,
         "this launch has expert DWDP with tensor_parallel_size=16"),
        (_DWDP_ATTACHED, dict(disable_overlap_scheduler=False),
         "this launch has expert DWDP with disable_overlap_scheduler=False"),
        (_DWDP_STANDALONE, dict(tensor_parallel_size=16),
         "this launch has no expert DWDP and enable_attention_dp=False"),
        (_DWDP_STANDALONE, dict(enable_attention_dp=True),
         "this launch has no expert DWDP and tensor_parallel_size=1"),
        (_DWDP_STANDALONE,
         dict(**_ATTENTION_DP, cuda_graph_config=CudaGraphConfig()),
         "requires cuda_graph_config=None, but cuda_graph_config is set"),
        (_DWDP_ATTACHED, dict(torch_compile_config=TorchCompileConfig()),
         "requires torch_compile_config=None, but torch_compile_config is set"),
        (_DWDP_STANDALONE,
         dict(**_ATTENTION_DP,
              prefill_cuda_graph_backend=PrefillCudaGraphBackend.BREAKABLE),
         "requires prefill_cuda_graph_backend='disabled', but "
         "prefill_cuda_graph_backend='breakable'"),
        (_DWDP_ATTACHED, dict(sleep_config=SleepConfig()),
         "requires sleep_config=None, but sleep_config is set"),
        (_DWDP_STANDALONE, dict(**_ATTENTION_DP, lora_config=LoraConfig()),
         "requires lora_config=None, but lora_config is set"),
        (_DWDP_ATTACHED,
         dict(speculative_config=MTPDecodingConfig(max_draft_len=1)),
         "requires speculative_config=None or a DSpark drafter with "
         "context_kv_only=True, but speculative_config is a MTPDecodingConfig"),
        (_DWDP_STANDALONE,
         dict(**_ATTENTION_DP,
              speculative_config=DSparkDecodingConfig(max_draft_len=4)),
         "requires speculative_config=None or a DSpark drafter with "
         "context_kv_only=True, but speculative_config is a "
         "DSparkDecodingConfig with context_kv_only=False"),
        (_DWDP_STANDALONE,
         dict(**_ATTENTION_DP,
              speculative_config=DFlashDecodingConfig(max_draft_len=4)),
         "requires speculative_config=None or a DSpark drafter with "
         "context_kv_only=True, but speculative_config is a "
         "DFlashDecodingConfig"),
        (_DWDP_STANDALONE, dict(**_ATTENTION_DP, enable_locality_domains=True),
         "requires enable_locality_domains=False, but "
         "enable_locality_domains=True"),
        (_DWDP_STANDALONE, dict(**_ATTENTION_DP, pipeline_parallel_size=2),
         "requires pipeline_parallel_size=1, but pipeline_parallel_size=2"),
        (_DWDP_STANDALONE,
         dict(**_ATTENTION_DP,
              context_parallel_size=2,
              cp_config=CpConfig(cp_type=CpType.ULYSSES)),
         "requires enable_attention_dp=False with Ulysses context parallelism "
         "(the dense group is the context-parallel group), but "
         "enable_attention_dp=True"),
        (_DWDP_STANDALONE, dict(context_parallel_size=2),
         "requires cp_config.cp_type=ULYSSES with context_parallel_size > 1, "
         "but cp_config.cp_type=None"),
        (_DWDP_STANDALONE,
         dict(context_parallel_size=2,
              cp_config=CpConfig(cp_type=CpType.HELIX)),
         "requires cp_config.cp_type=ULYSSES with context_parallel_size > 1"),
        (_DWDP_STANDALONE,
         dict(context_parallel_size=2,
              tensor_parallel_size=2,
              cp_config=CpConfig(cp_type=CpType.ULYSSES)),
         "requires tensor_parallel_size=1 with Ulysses context parallelism"),
        (_DWDP_STANDALONE, dict(**_ATTENTION_DP, context_parallel_size=0),
         "requires context_parallel_size >= 1, but context_parallel_size=0"),
    ],
                             ids=[
                                 "attached-tensor_parallel",
                                 "attached-overlap_scheduler",
                                 "standalone-without_attention_dp",
                                 "standalone-tensor_parallel_1",
                                 "cuda_graph_config", "torch_compile_config",
                                 "prefill_cuda_graph_backend", "sleep_config",
                                 "lora_config", "speculative_config",
                                 "dspark-without-context-kv-only",
                                 "dflash-speculative-config",
                                 "enable_locality_domains", "pipeline_parallel",
                                 "ulysses-with-attention_dp",
                                 "cp-without-cp_config", "non-ulysses-cp",
                                 "ulysses-with-tp", "nonpositive-cp"
                             ])
    def test_dense_dwdp_requirements(self, dwdp: dict, fields: dict,
                                     error: str) -> None:
        with pytest.raises(ValueError, match=re.escape(error)) as raised:
            self._check(dwdp, **fields)
        message = str(raised.value)
        assert message.startswith("Dense DWDP (dwdp_config.enable_dense) ")
        assert message.endswith("Change the launch configuration or set "
                                "dwdp_config.enable_dense=False.")


@pytest.mark.cpu_only
@pytest.mark.parametrize("overrides", [
    {
        "use_kv_cache_manager_v2": False
    },
    {
        "host_cache_size": 1
    },
    {
        "disk_cache_size": 1,
        "disk_cache_path": "/tmp"
    },
])
def test_completion_reservation_rejects_incompatible_config(
        overrides: dict[str, bool | int | str]) -> None:
    with pytest.raises(ValueError,
                       match="enable_disagg_completion_reservation"):
        KvCacheConfig(enable_disagg_completion_reservation=True, **overrides)


@pytest.mark.cpu_only
def test_auto_v1_warns_when_completion_reservation_cannot_take_effect() -> None:
    args = TorchLlmArgs(
        model="/tmp/dummy_model",
        kv_cache_config=KvCacheConfig(
            use_kv_cache_manager_v2="auto",
            enable_disagg_completion_reservation=True,
            host_cache_size=0,
        ),
        cache_transceiver_config=CacheTransceiverConfig(
            backend="NIXL", transceiver_runtime="CPP"),
    )
    with patch("tensorrt_llm.llmapi.llm_utils.logger.warning") as warning:
        _resolve_kv_cache_manager_v2_auto(
            args, TestKvCacheManagerV2AutoResolution._PreferV2)
    assert args.kv_cache_config.use_kv_cache_manager_v2 is False
    assert any(
        "enable_disagg_completion_reservation will not take effect" in str(item)
        for item in warning.call_args_list)
    # The resolved config stays valid when reloaded.
    assert args.kv_cache_config.enable_disagg_completion_reservation is False
    reloaded = KvCacheConfig.model_validate(args.kv_cache_config.model_dump())
    assert reloaded.use_kv_cache_manager_v2 is False


@pytest.mark.cpu_only
class TestKvCacheConnectorAdmissionQuery:
    """kv_connector_config.admission_query: admission-time connector queries."""

    @staticmethod
    def _config(**kwargs):
        from tensorrt_llm.llmapi.llm_args import KvCacheConnectorConfig
        return KvCacheConnectorConfig(connector="mooncake-store", **kwargs)

    def test_off_by_default(self) -> None:
        assert self._config().admission_query is None

    def test_empty_mapping_enables_page_booking_only(self) -> None:
        admission = self._config(admission_query={}).admission_query
        # {} admits no chunk uncharged and has no other setting.
        assert admission.model_dump() == {"max_uncharged_parks": 0}

    def test_round_trip(self) -> None:
        from tensorrt_llm.llmapi.llm_args import KvCacheConnectorConfig
        config = self._config(admission_query={"max_uncharged_parks": 4})
        dumped = config.model_dump()
        assert dumped["admission_query"] == {"max_uncharged_parks": 4}
        restored = KvCacheConnectorConfig.model_validate_json(
            config.model_dump_json())
        assert restored.admission_query == config.admission_query

    def test_negative_parks_are_rejected(self) -> None:
        with pytest.raises(ValidationError, match="max_uncharged_parks"):
            self._config(admission_query={"max_uncharged_parks": -1})

    def test_unknown_key_is_rejected(self) -> None:
        with pytest.raises(ValidationError, match="max_parks"):
            self._config(admission_query={"max_parks": 1})
