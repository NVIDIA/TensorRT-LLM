# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models.modeling_utils import apply_quant_config_exclude_modules
from tensorrt_llm._torch.moe.fused_moe import nccl_ep_utils
from tensorrt_llm._torch.moe.fused_moe.activation import (
    DEFAULT_MOE_ACTIVATION,
    ActivationParamShape,
    MoEActivationSupport,
    SiTuActivation,
)
from tensorrt_llm._torch.moe.fused_moe.communication import communication_factory
from tensorrt_llm._torch.moe.fused_moe.communication.nccl_ep import NcclEP
from tensorrt_llm._torch.moe.fused_moe.configurable_moe import _BACKEND_SYNC_ATTRS, ConfigurableMoE
from tensorrt_llm._torch.moe.fused_moe.impl_contract import MoEInputRequirement
from tensorrt_llm._torch.moe.fused_moe.moe_scheduler import MoESchedulerKind
from tensorrt_llm._torch.utils import ActivationType
from tensorrt_llm.models.modeling_utils import QuantAlgo, QuantConfig

# Nothing here allocates: the quant-config tests drive ``create_weights`` with
# construction stubbed out, and the activation test only builds a carrier. The
# marker is also what makes the file reachable: the CPU stage lists this
# directory but collects only files that carry it.
pytestmark = pytest.mark.cpu_only


def _wrapper() -> ConfigurableMoE:
    wrapper = ConfigurableMoE.__new__(ConfigurableMoE)
    torch.nn.Module.__init__(wrapper)
    wrapper.num_experts = 8
    # Divides ``num_experts`` so ``_reject_non_divisible_ep_backend`` returns at
    # the divisibility check. It must not fall past it: the branch below reads
    # ``type(self.backend)._supports_non_divisible_ep``, and the backend here is
    # a ``Mock`` *instance*, so that lookup lands on the ``Mock`` class and
    # raises. Assigned because ``__new__`` skipped the ``MoE.__init__`` that
    # normally derives it from the mapping.
    wrapper.ep_size = 1
    wrapper.hidden_size = 16
    wrapper.intermediate_size = 32
    wrapper.dtype = torch.bfloat16
    wrapper.reduce_results = False
    wrapper.aux_stream_dict = None
    wrapper.weight_loading_mode = None
    wrapper.apply_router_weight_on_input = False
    # Both are read while the backend is being built: the carrier goes to
    # ``resolve_moe_cls`` and to ``install_activation_params``, the kind to
    # ``infer_swiglu_gptoss_style``. ``__new__`` skipped the ``__init__`` that
    # normally assigns them, so a fixture that sets neither fails before
    # reaching the quant-config behaviour these tests are about.
    wrapper.activation = DEFAULT_MOE_ACTIVATION
    wrapper.activation_type = ActivationType(DEFAULT_MOE_ACTIVATION.kind)
    wrapper.routing_method = Mock()
    wrapper.comm = None
    wrapper._override_quant_config = None
    for attr in _BACKEND_SYNC_ATTRS:
        setattr(wrapper, attr, None)
    return wrapper


def _backend_mock() -> Mock:
    """A ``Mock`` backend that survives ``install_activation_params``.

    That call cannot be patched out here: ``ConfigurableMoE`` makes it on the
    backend after the EPLB sync *and* inside ``create_weights``, which is the
    code path under test. A bare ``Mock`` slips past
    ``resolve_activation_support`` -- every attribute of a Mock is callable, so
    the override branch is taken -- and then fails inside
    ``materialize_activation_params``, which uses the returned Mock as a real
    declaration. Declaring a real one keeps the failure surface at the quant
    config. Still GPU-free: ``DEFAULT_MOE_ACTIVATION`` carries no constants, so
    every register short-circuits to None without allocating.
    """
    backend = Mock()
    backend.activation = DEFAULT_MOE_ACTIVATION
    backend.resolve_activation_support = Mock(
        return_value=MoEActivationSupport(
            kinds=frozenset({ActivationType.Swiglu}),
            alpha_beta=ActivationParamShape.PER_EXPERT_TENSOR,
            limit=ActivationParamShape.PER_EXPERT_TENSOR,
        )
    )
    return backend


def _create_backend(
    wrapper: ConfigurableMoE,
    model_config: ModelConfig,
    override_quant_config: QuantConfig | None = None,
) -> tuple[Mock, ModelConfig]:
    """Build a mock backend; returns it and the config it was built with."""
    backend = _backend_mock()
    with (
        patch(
            "tensorrt_llm._torch.moe.fused_moe.create_moe.resolve_moe_cls",
            return_value=Mock(),
        ),
        patch(
            "tensorrt_llm._torch.moe.fused_moe.create_moe.create_moe_backend",
            return_value=backend,
        ) as create_moe_backend,
    ):
        backend_config = wrapper._create_and_sync_backend(
            model_config=model_config,
            routing_method=Mock(),
            override_quant_config=override_quant_config,
        )
    # The wrapper reads its own settings from what it returns.
    assert backend_config is create_moe_backend.call_args.kwargs["model_config"]
    return backend, backend_config


def test_layerwise_quant_config_is_applied_before_weight_creation() -> None:
    global_config = QuantConfig()
    layer_config = QuantConfig()
    model_config = ModelConfig(
        quant_config=global_config,
        quant_config_dict={"model.layers.0.mlp.experts": layer_config},
    )
    wrapper = _wrapper()
    wrapper.quant_config = global_config

    backend, _ = _create_backend(wrapper, model_config)

    backend.create_weights.assert_not_called()
    wrapper.quant_config = layer_config
    wrapper.create_weights()

    assert backend.quant_config is layer_config
    backend.create_weights.assert_called_once_with()


def test_override_builds_the_backend_on_a_shallow_copy() -> None:
    """The backend sees the override; the caller's config, and the per-weight
    ``quant_config_dict`` every layer shares, are left as they were."""
    global_config = QuantConfig()
    override = QuantConfig(quant_algo=QuantAlgo.FP8)
    model_config = ModelConfig(
        quant_config=global_config,
        quant_config_dict={"model.layers.0.mlp.experts": override},
    )

    _, backend_config = _create_backend(_wrapper(), model_config, override)

    assert backend_config is not model_config
    assert backend_config.quant_config is override
    assert backend_config.quant_config_dict is model_config.quant_config_dict
    assert model_config.quant_config is global_config


def test_comm_uses_backend_override_quantization(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unquantized MTP override reaches communication without changing the model config."""
    global_config = QuantConfig(quant_algo=QuantAlgo.NVFP4)
    layer_config = QuantConfig()
    model_config = ModelConfig(quant_config=global_config)
    wrapper = _wrapper()
    wrapper.model_config = model_config
    wrapper.quant_config = global_config
    wrapper._override_quant_config = layer_config

    backend, _ = _create_backend(wrapper, model_config, override_quant_config=layer_config)
    backend.scheduler_kind = MoESchedulerKind.EXTERNAL_COMM
    wrapper.enable_dwdp = False
    wrapper.communication_method = None
    factory = Mock()
    monkeypatch.setattr(communication_factory.CommunicationFactory, "create_strategy", factory)

    assert wrapper._create_comm_strategy_auto() is factory.return_value
    effective_config = factory.call_args.kwargs["model_config"]
    assert effective_config.quant_config is layer_config
    assert effective_config.mapping is model_config.mapping
    assert model_config.quant_config is global_config


@pytest.mark.parametrize("routing_scales_dtype", [None, torch.bfloat16, torch.float32])
def test_comm_receives_backend_routing_scales_dtype(
    monkeypatch: pytest.MonkeyPatch, routing_scales_dtype: torch.dtype | None
) -> None:
    """The comm strategy learns the dtype the scheduler casts routing weights to."""
    model_config = ModelConfig(quant_config=QuantConfig())
    wrapper = _wrapper()
    wrapper.model_config = model_config
    wrapper.quant_config = model_config.quant_config
    backend, _ = _create_backend(wrapper, model_config)
    backend.scheduler_kind = MoESchedulerKind.EXTERNAL_COMM
    backend.input_requirement = MoEInputRequirement(routing_scales_dtype=routing_scales_dtype)
    wrapper.enable_dwdp = False
    wrapper.communication_method = None
    factory = Mock()
    monkeypatch.setattr(communication_factory.CommunicationFactory, "create_strategy", factory)

    assert wrapper._create_comm_strategy_auto() is factory.return_value
    assert factory.call_args.kwargs["routing_scales_dtype"] == routing_scales_dtype


def test_nccl_ep_layer_quantization_finalization(monkeypatch: pytest.MonkeyPatch) -> None:
    """Late unquantized settings disable quantized dispatch and combine before context creation."""
    monkeypatch.setattr(nccl_ep_utils, "is_nccl_ep_installed", lambda: True)
    monkeypatch.setattr(nccl_ep_utils, "nccl_ep_supports_version", lambda _: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    fake_ep = SimpleNamespace(Layout=SimpleNamespace(RANK_MAJOR=object()))
    monkeypatch.setitem(sys.modules, "nccl", SimpleNamespace(ep=fake_ep))
    monkeypatch.setitem(sys.modules, "nccl.ep", fake_ep)
    get_context = Mock(return_value=object())
    monkeypatch.setattr(nccl_ep_utils, "get_nccl_ep_context", get_context)
    global_config = QuantConfig(quant_algo=QuantAlgo.NVFP4)
    layer_config = QuantConfig()
    model_config = ModelConfig(
        quant_config=global_config,
        quant_config_dict={"model.layers.0.mlp.experts": layer_config},
    )
    wrapper = _wrapper()
    wrapper.quant_config = global_config
    _create_backend(wrapper, model_config)
    comm = NcclEP(
        mapping=SimpleNamespace(moe_ep_size=2, moe_ep_rank=0),
        num_slots=32,
        hidden_size=4096,
        quant_config=global_config,
        use_low_precision_combine=True,
    )
    wrapper.comm = comm
    assert comm.supports_post_quant_dispatch()
    assert comm.use_low_precision_combine

    wrapper.quant_config = layer_config
    wrapper.create_weights()

    assert not comm.supports_post_quant_dispatch()
    assert not comm.use_low_precision_combine
    assert comm._get_context() is get_context.return_value
    assert get_context.call_args.kwargs["external_fp8"] is False
    assert get_context.call_args.kwargs["external_nvfp4"] is False


def test_exclusions_only_recreate_matching_moe_weights() -> None:
    quant_config = QuantConfig(
        quant_algo=QuantAlgo.FP8,
        exclude_modules=["*kv_b_proj*", "*k_b_proj*", "*eh_proj"],
    )
    model_config = ModelConfig(quant_config=quant_config)
    wrapper = _wrapper()
    wrapper.quant_config = quant_config

    backend, _ = _create_backend(wrapper, model_config)

    assert backend.quant_config is quant_config
    backend.create_weights.assert_called_once_with()
    backend.create_weights.reset_mock()
    backend._weights_created = True

    root = torch.nn.Module()
    root.model_config = ModelConfig(
        quant_config=QuantConfig(
            quant_algo=QuantAlgo.FP8,
            exclude_modules=["experts"],
        )
    )
    root.experts = wrapper

    apply_quant_config_exclude_modules(root.model_config, root.named_modules())

    assert not backend._weights_created
    wrapper.create_weights()
    assert wrapper.quant_config.quant_algo is None
    assert backend.quant_config.quant_algo is None
    backend.create_weights.assert_called_once_with()


@pytest.mark.parametrize("missing", ["gate_softcap", "linear_softcap"])
def test_situ_activation_rejects_a_missing_soft_cap(missing: str) -> None:
    """Absence is a rejection for a soft cap, unlike for a clamp.

    ``swiglu_limit`` has a value that encodes "unclamped", so omitting it is
    how a caller asks for plain SwiGLU. A soft cap has no such value -- the
    kernel divides by it -- so the two neighbouring constants cannot be given
    one rule.
    """
    caps = {"gate_softcap": 1.0, "linear_softcap": 1.0}
    caps[missing] = None

    with pytest.raises(ValueError, match=f"SiTu {missing}"):
        SiTuActivation(**caps)
