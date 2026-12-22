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
"""The llm_args the layer-wise benchmark Runner hands to ModelLoader.

No GPU and no checkpoint: ModelLoader is replaced by a stub that records its
arguments and stops construction before any model is built.
"""

import pytest
import torch

from tensorrt_llm.llmapi.llm_args import MoeLoadBalancerConfig, MoePerLayerDynamicLoadBalancerConfig
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.tools.layer_wise_benchmarks import runner as runner_module

pytestmark = pytest.mark.cpu_only


class _StopBeforeLoad(Exception):
    pass


def test_runner_llm_args_follow_mapping_and_model_defaults(monkeypatch):
    recorded = {}

    class _RecordingModelLoader:
        @staticmethod
        def load_config_and_apply_defaults(checkpoint_dir, llm_args, checkpoint_loader):
            # Which config loader is active while the defaults are resolved.
            recorded["config_loader"] = (
                runner_module.tensorrt_llm._torch.model_config.load_pretrained_config.__name__
            )
            # Stand-in for a model default that the checkpoint would apply.
            return llm_args.model_copy(update={"max_beam_width": 3})

        def __init__(self, **kwargs):
            recorded["kwargs"] = kwargs
            raise _StopBeforeLoad

    monkeypatch.setattr(runner_module, "ModelLoader", _RecordingModelLoader)
    monkeypatch.setattr(runner_module, "construct_checkpoint_loader", lambda *args: object())

    mapping = Mapping(
        world_size=4,
        rank=2,
        tp_size=4,
        moe_ep_size=4,
        enable_attention_dp=True,
        gpus_per_node=4,
    )
    with pytest.raises(_StopBeforeLoad):
        runner_module.Runner(
            "/nonexistent/checkpoint",
            mapping,
            load_format="DUMMY",
            moe_backend="CUTLASS",
            layer_indices=[0],
            scaled_from=None,
            max_seq_len=128,
            max_num_tokens=128,
            moe_max_num_tokens=128,
            kv_cache_dtype="auto",
            mamba_ssm_cache_dtype="auto",
            use_low_precision_moe_combine=False,
            use_cuda_graph=False,
            vision_config="none",
        )

    llm_args = recorded["kwargs"]["llm_args"]
    assert recorded["kwargs"]["mapping"] is mapping
    # A nonzero rank needs llm_args whose parallelism matches the mapping.
    assert llm_args.tensor_parallel_size == 4
    assert llm_args.moe_expert_parallel_size == 4
    assert llm_args.enable_attention_dp
    assert llm_args.parallel_config.to_mapping().world_size == 4
    # The model defaults reach ModelLoader ...
    assert llm_args.max_beam_width == 3
    # ... and are resolved from the text-only config the model loads with.
    assert recorded["config_loader"] == "load_pretrained_config_text_only"


@pytest.mark.parametrize(
    ("load_balancer", "use_cuda_graph", "error"),
    [
        (MoePerLayerDynamicLoadBalancerConfig(num_slots=408), True, "does not support CUDA graphs"),
        (MoeLoadBalancerConfig(num_slots=384, layer_updates_per_iter=1), False, "static standard"),
    ],
)
def test_runner_rejects_load_balancers_a_layer_slice_cannot_run(
    load_balancer, use_cuda_graph, error
):
    with pytest.raises(ValueError, match=error):
        runner_module._check_load_balancer_support(load_balancer, use_cuda_graph)


@pytest.mark.parametrize(
    ("load_balancer", "use_cuda_graph"),
    [
        (None, True),
        (MoePerLayerDynamicLoadBalancerConfig(num_slots=408), False),
        (MoeLoadBalancerConfig(num_slots=384, layer_updates_per_iter=0), True),
    ],
)
def test_runner_accepts_load_balancers_a_layer_slice_can_run(load_balancer, use_cuda_graph):
    runner_module._check_load_balancer_support(load_balancer, use_cuda_graph)


def test_balanced_routing_routes_logits_routed_backends_on_the_host():
    """Balanced routing reaches the TRTLLM-Gen BF16 leaf, which routes inside its op from the logits.

    The leaf never calls routing_method.apply; while the balanced replacement is active it routes on the host, and
    afterwards in the op again.
    """
    from types import SimpleNamespace

    from tensorrt_llm._torch.moe.fused_moe.trtllm_gen.trtllm_bf16 import TrtllmTrtllmGenBf16Impl
    from tensorrt_llm.tools.layer_wise_benchmarks.runner import BalanceMethod, Runner

    routing = SimpleNamespace(
        apply=lambda logits, input_ids=None: (None, None),
        apply_with_sort=lambda *args, **kwargs: None,
        top_k=2,
    )
    # A stand-in built without the leaf's __init__ (no weights): only the routing decision is exercised.
    backend = TrtllmTrtllmGenBf16Impl.__new__(TrtllmTrtllmGenBf16Impl)
    torch.nn.Module.__init__(backend)
    moe = SimpleNamespace(
        routing_method=routing, num_experts=8, forward_impl=lambda *a, **k: None, backend=backend
    )
    runner = SimpleNamespace(
        model_config=SimpleNamespace(
            moe_backend="TRTLLM",
            mapping=SimpleNamespace(enable_attention_dp=False, tp_rank=0, dp_size=1, moe_ep_size=1),
        ),
        layer_indices=[0],
        model=SimpleNamespace(
            model=SimpleNamespace(layers=[SimpleNamespace(mlp=SimpleNamespace(experts=moe))])
        ),
    )
    assert backend._requires_separated_routing() is False
    with Runner.replace_routing_method_ctx(runner, BalanceMethod.Balanced, 1.0):
        assert backend._requires_separated_routing() is True
    assert backend._requires_separated_routing() is False


def test_create_kv_cache_manager_excludes_declared_recurrent_mla_from_pure_mla(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pure-MLA selection excludes any recurrent MLA model via declares_recurrent_state."""
    from types import SimpleNamespace

    from tensorrt_llm._torch.recurrent_state_spec import (
        LayerKind,
        LayerStateSpec,
        RecurrentStateSpec,
    )

    created: list[tuple[tuple[object, ...], dict[str, object]]] = []

    class _PureMlaManager:
        def __init__(self, *args: object, **kwargs: object) -> None:
            created.append((args, kwargs))

        def add_dummy_requests(self, *args: object, **kwargs: object) -> bool:
            return True

    def _run_with_model_config(model_config: SimpleNamespace) -> object:
        created.clear()
        monkeypatch.setattr(
            runner_module.ModelConfig,
            "from_pretrained",
            classmethod(lambda cls, path: model_config),
        )
        monkeypatch.setattr(runner_module, "validate_and_set_kv_cache_quant", lambda *a, **k: None)
        monkeypatch.setattr(
            runner_module, "validate_and_set_mamba_ssm_cache_dtype", lambda *a, **k: None
        )
        monkeypatch.setattr(
            runner_module, "get_kv_cache_manager_cls", lambda *a, **k: _PureMlaManager
        )
        return runner_module.Runner.create_kv_cache_manager(
            "/nonexistent/checkpoint",
            Mapping(),
            tokens_per_block=64,
            max_batch_size=1,
            max_seq_len=64,
            kv_cache_dtype="auto",
            mamba_ssm_cache_dtype="auto",
            layer_indices=[0],
            vision_config="keep",
        )

    def _mla_model_config(
        architecture: str, *, modeling_v2_target: type | None = None
    ) -> SimpleNamespace:
        pretrained = SimpleNamespace(
            architectures=[architecture],
            kv_lora_rank=32,
            qk_rope_head_dim=8,
            num_hidden_layers=2,
            vocab_size=128,
            torch_dtype=torch.bfloat16,
        )
        return SimpleNamespace(
            pretrained_config=pretrained,
            quant_config=SimpleNamespace(kv_cache_quant_algo=None),
            enable_flash_mla=False,
            sparse_attention_config=None,
            modeling_v2_target=modeling_v2_target,
        )

    # Pure MLA model enters the pure-MLA manager construction branch.
    _run_with_model_config(_mla_model_config("DeepseekV3ForCausalLM"))
    assert len(created) == 1

    # A recurrent MLA model declared only through modeling_v2_target (not in config_utils)
    # bypasses the pure-MLA branch instead of constructing a pure-MLA cache.
    spec = RecurrentStateSpec(layers=(LayerStateSpec(kind=LayerKind.RECURRENT),))
    recurrent_target = type(
        "_RecurrentMlaTarget",
        (),
        {"get_recurrent_state_spec": staticmethod(lambda cfg, *, quant_config=None: spec)},
    )
    with pytest.raises(NotImplementedError, match="Unsupported config"):
        _run_with_model_config(
            _mla_model_config("UnknownRecurrentMlaForCausalLM", modeling_v2_target=recurrent_target)
        )
    assert created == []
