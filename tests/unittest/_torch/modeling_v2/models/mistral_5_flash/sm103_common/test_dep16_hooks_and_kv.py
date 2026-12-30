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
"""CPU unit tests for SM103 Track SM103:
  1. High-Concurrency Grace Host KV (>180 -> 320 GiB/GPU cap, 192 GiB CTX/Agg default, opt-out=0,
     GEN role exclusion, fleet-MIN safety) & NVMe Disk KV / block_reuse_config pass-through on
     SM103 targets (with unmodified mxfp4__sm_10x__default rejecting host/disk offload).
  2. RuntimeHooks SM103 (gpu_timestamps, prioritize_decode_graphs, postlaunch_admission,
     bounce_scatter_on_order_stream, ctx_batch_wait_skip, ctx_only_preemption, ctx_srpt_aging,
     ctx_oop_retry_gate, spec_offsets_op, opt-in Sm103SpecStepFold, Sm103ExecutorEvents,
     disagg_gen_prefetch_requests=0 hybrid-safe default) + VLM outer-class runtime_hooks exposure
     on Mistral5FlashMxfp4Sm103{Tep,Dep}ForConditionalGenerationV2.
  3. SM103 DEP16 (world_size=16, (16, True, 1, 16)) end-to-end routing, A2A geometry & layout,
     tile selection, 512//16=32 local experts, 262144//16=16384 16B-aligned vocab sharding,
     ADP LM head crossover & 16-rank CPU argmax / FP32 parity, and Sm103DepMTPEagleWorker guards.
  4. MTPIndexShare default-OFF, >=640 capture buffer pre-sizing in post_load_weights / warmup_indexer
     / _derive_first_step, capture-safety RuntimeError guard, normalized CUDA device compare, and
     end-to-end draft step 0 capture -> steps 1..2 reuse parity when sm103_default.

Runs cleanly both with full ``tensorrt_llm.bindings`` AND on pure-Python CPU hosts without
compiled C++ extensions (matching ``test_sm103_b4_kv_and_hooks.py``).
"""

from __future__ import annotations

import ast
import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

pytestmark = pytest.mark.cpu_only

_REPO_ROOT = Path(__file__).resolve().parents[7]
_ML5_DIR = _REPO_ROOT / "tensorrt_llm" / "_torch" / "modeling_v2" / "models" / "mistral_5_flash"
_RUNTIME_HOOKS_PATH = _REPO_ROOT / "tensorrt_llm" / "_torch" / "pyexecutor" / "runtime_hooks.py"


def _load_b7_1_modules():
    """Import SM103 modules normally when bindings exist, else standalone with minimal stubs."""
    try:
        from tensorrt_llm._torch.configs.mistral_5_flash import Mistral5FlashConfig
        from tensorrt_llm._torch.modeling_v2._router_index import NoTarget
        from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash import archs, routing
        from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep import (
            modeling as dep_modeling,
        )
        from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep.kernels.comm import (
            adp_rows_exchange,
            moe_a2a,
        )
        from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep.kernels.moe import (
            ep_moe_fused as ep_kernels,
        )
        from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep.multimodal import (
            Mistral5FlashMxfp4Sm103DepForConditionalGenerationV2,
        )
        from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep.ops import (
            adp_vocab_head,
            ep_moe_fused,
        )
        from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__tep.modeling import (
            Mistral5FlashMxfp4Sm103TepForCausalLM,
        )
        from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__tep.multimodal import (
            Mistral5FlashMxfp4Sm103TepForConditionalGenerationV2,
        )
        from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common import (
            cache_manager as sm103_cm,
        )
        from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common import (
            layer_views as sm103_views,
        )
        from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common import (
            mtp as sm103_mtp,
        )
        from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.attention import (
            sm103_b4_topk,
        )
        from tensorrt_llm._torch.pyexecutor.runtime_hooks import (
            RuntimeHooks,
            class_runtime_hooks,
            runtime_hooks_of,
        )
        from tensorrt_llm.llmapi.llm_args import LoadFormat
        from tensorrt_llm.mapping import Mapping
        from tensorrt_llm.quantization.mode import QuantAlgo

        return SimpleNamespace(
            has_bindings=True,
            Mistral5FlashConfig=Mistral5FlashConfig,
            NoTarget=NoTarget,
            archs=archs,
            routing=routing,
            dep_modeling=dep_modeling,
            adp_rows_exchange=adp_rows_exchange,
            moe_a2a=moe_a2a,
            ep_kernels=ep_kernels,
            ep_moe_fused=ep_moe_fused,
            adp_vocab_head=adp_vocab_head,
            tep_causal_cls=Mistral5FlashMxfp4Sm103TepForCausalLM,
            tep_vlm_cls=Mistral5FlashMxfp4Sm103TepForConditionalGenerationV2,
            dep_causal_cls=dep_modeling.Mistral5FlashMxfp4Sm103DepForCausalLM,
            dep_vlm_cls=Mistral5FlashMxfp4Sm103DepForConditionalGenerationV2,
            sm103_cm=sm103_cm,
            sm103_views=sm103_views,
            sm103_mtp=sm103_mtp,
            sm103_b4_topk=sm103_b4_topk,
            RuntimeHooks=RuntimeHooks,
            class_runtime_hooks=class_runtime_hooks,
            runtime_hooks_of=runtime_hooks_of,
            LoadFormat=LoadFormat,
            Mapping=Mapping,
            QuantAlgo=QuantAlgo,
        )
    except (ModuleNotFoundError, ImportError, RuntimeError) as exc:
        msg = str(exc)
        if not any(
            m in msg
            for m in (
                "tensorrt_llm.bindings",
                "No module named 'tensorrt_llm'",
                "No module named 'nvtx'",
                "libmpi",
            )
        ):
            raise

    def _exec(mod_name: str, path: Path) -> types.ModuleType:
        spec = importlib.util.spec_from_file_location(mod_name, path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = module
        spec.loader.exec_module(module)
        return module

    stub_names = [
        "tensorrt_llm",
        "tensorrt_llm._utils",
        "tensorrt_llm.logger",
        "tensorrt_llm.bindings",
        "tensorrt_llm.bindings.executor",
        "tensorrt_llm.functional",
        "tensorrt_llm.mapping",
        "tensorrt_llm.llmapi",
        "tensorrt_llm.llmapi.llm_args",
        "tensorrt_llm.quantization",
        "tensorrt_llm.quantization.mode",
        "tensorrt_llm.runtime",
        "tensorrt_llm.runtime.kv_cache_manager_v2",
        "tensorrt_llm._torch",
        "tensorrt_llm._torch.configs",
        "tensorrt_llm._torch.configs.mistral_5_flash",
        "tensorrt_llm._torch.distributed",
        "tensorrt_llm._torch.distributed.ops",
        "tensorrt_llm._torch.distributed.mnnvl_memory",
        "tensorrt_llm._torch.moe",
        "tensorrt_llm._torch.moe.fused_moe",
        "tensorrt_llm._torch.moe.fused_moe.moe_comm_timeout_guard",
        "tensorrt_llm._torch.models",
        "tensorrt_llm._torch.models.modeling_utils",
        "tensorrt_llm._torch.modules",
        "tensorrt_llm._torch.modules.logits_cast",
        "tensorrt_llm._torch.modules.logits_processor",
        "tensorrt_llm._torch.modules.multi_stream_utils",
        "tensorrt_llm._torch.speculative",
        "tensorrt_llm._torch.speculative.eagle3",
        "tensorrt_llm._torch.speculative.vocab_parallel",
        "tensorrt_llm._torch.pyexecutor",
        "tensorrt_llm._torch.pyexecutor.runtime_hooks",
        "tensorrt_llm._torch.pyexecutor.llm_request",
        "tensorrt_llm._torch.pyexecutor.request_utils",
        "tensorrt_llm._torch.pyexecutor.model_loader",
        "tensorrt_llm._torch.pyexecutor.scheduler",
        "tensorrt_llm._torch.pyexecutor.scheduler.rank_state",
        "tensorrt_llm._torch.pyexecutor.scheduler.adp_router",
        "tensorrt_llm._torch.modeling_v2",
        "tensorrt_llm._torch.modeling_v2._features",
        "tensorrt_llm._torch.modeling_v2._router_index",
        "tensorrt_llm._torch.modeling_v2.catalog",
        "tensorrt_llm._torch.modeling_v2.catalog._op",
        "tensorrt_llm._torch.modeling_v2.catalog.attention",
        "tensorrt_llm._torch.modeling_v2.catalog.attention.thop_attention",
        "tensorrt_llm._torch.modeling_v2.catalog.comm",
        "tensorrt_llm._torch.modeling_v2.catalog.comm.allgather",
        "tensorrt_llm._torch.modeling_v2.catalog.comm.allreduce",
        "tensorrt_llm._torch.modeling_v2.catalog.comm.reducescatter",
        "tensorrt_llm._torch.modeling_v2.catalog.gemm",
        "tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm",
        "tensorrt_llm._torch.modeling_v2.models",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.archs",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.attention_metadata",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.cache_manager",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.multimodal",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.ops",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.ops.attention",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.ops.attention.fp8_dsa_indexer",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.ops.moe",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.ops.moe.mxfp4_clamped_relu2",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.adp_router",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.cache_manager",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.attention",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.attention.lowm_topk",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.attention.sm103_b4_topk",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.gemm",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.gemm.low_m_bf16",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.moe",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.moe.prefill_group_gemm",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.moe.router_and_sort",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.moe.runner",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.moe.w4a8_clamped_relu2_1cta",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.moe.w4a8_clamped_relu2_2cta",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.mxfp8_fused_quant",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.wide_residual",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.layer_views",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.logits",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.mtp",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.ops",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.ops.dense_gemm",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.ops.mxfp8_dense",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.ops.ssm",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.ops.ssm.gdp_prefill_chunk",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__tep",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__tep.modeling",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__tep.multimodal",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep.kernels",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep.kernels.comm",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep.kernels.comm.adp_rows_exchange",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep.kernels.comm.moe_a2a",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep.kernels.decode_fusions",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep.kernels.moe",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep.kernels.moe.ep_moe_fused",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep.ops",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep.ops.adp_vocab_head",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep.ops.ep_moe_fused",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep.weights",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep.modeling",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep.multimodal",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_10x__default",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_10x__default.modeling",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_10x__default.multimodal",
    ]
    saved = {name: sys.modules.get(name) for name in stub_names}
    try:
        for name in stub_names:
            mod = types.ModuleType(name)
            mod.__path__ = []  # type: ignore[attr-defined]
            sys.modules[name] = mod

        sys.modules["tensorrt_llm._utils"].prefer_pinned = lambda: False  # type: ignore[attr-defined]
        sys.modules["tensorrt_llm.logger"].logger = SimpleNamespace(  # type: ignore[attr-defined]
            debug=lambda *a, **k: None,
            info=lambda *a, **k: None,
            info_once=lambda *a, **k: None,
            warning=lambda *a, **k: None,
            warning_once=lambda *a, **k: None,
        )

        class _StubNoTarget(Exception):
            pass

        class _StubLoadFormat:
            AUTO = "auto"

        class _StubQuantAlgo:
            W4A16_MXFP4 = "W4A16_MXFP4"
            FP8 = "FP8"
            NVFP4 = "NVFP4"

        class _StubAllReduceStrategy:
            AUTO = 0
            NCCL = 1
            MNNVL = 2

        class _StubMapping:
            def __init__(
                self,
                *,
                world_size: int = 1,
                rank: int = 0,
                gpus_per_node: int = 4,
                tp_size: int = 1,
                pp_size: int = 1,
                cp_size: int = 1,
                moe_ep_size: int = 1,
                moe_tp_size: int = 1,
                enable_attention_dp: bool = False,
            ) -> None:
                self.world_size = world_size
                self.rank = rank
                self.gpus_per_node = gpus_per_node
                self.tp_size = tp_size
                self.tp_rank = rank
                self.tp_group = list(range(tp_size))
                self.pp_size = pp_size
                self.cp_size = cp_size
                self.attn_cp_size = cp_size
                self.moe_ep_size = moe_ep_size
                self.moe_ep_rank = rank % max(1, moe_ep_size)
                self.moe_tp_size = moe_tp_size
                self.moe_tp_rank = 0
                self.enable_attention_dp = enable_attention_dp
                self.enable_lm_head_tp_in_adp = False
                self.dwdp_enabled = False

            def has_pp(self) -> bool:
                return self.pp_size > 1

        sys.modules["tensorrt_llm.functional"].AllReduceStrategy = _StubAllReduceStrategy  # type: ignore[attr-defined]
        sys.modules["tensorrt_llm.mapping"].Mapping = _StubMapping  # type: ignore[attr-defined]
        sys.modules["tensorrt_llm.llmapi.llm_args"].LoadFormat = _StubLoadFormat  # type: ignore[attr-defined]
        sys.modules["tensorrt_llm.quantization.mode"].QuantAlgo = _StubQuantAlgo  # type: ignore[attr-defined]
        sys.modules["tensorrt_llm._torch.distributed.ops"].MNNVLAllReduce = SimpleNamespace(  # type: ignore[attr-defined]
            is_mnnvl=lambda *a, **k: False
        )
        sys.modules["tensorrt_llm._torch.distributed.mnnvl_memory"].MnnvlMemory = SimpleNamespace()  # type: ignore[attr-defined]
        sys.modules[
            "tensorrt_llm._torch.moe.fused_moe.moe_comm_timeout_guard"
        ].register_moe_comm_timeout_proxy = lambda *a, **k: None  # type: ignore[attr-defined]

        def _identity_decorator(*a, **k):
            return lambda fn: fn

        ri = sys.modules["tensorrt_llm._torch.modeling_v2._router_index"]
        ri.NoTarget = _StubNoTarget  # type: ignore[attr-defined]
        ri.engine_kv_cache_quant_algo = lambda mc, la: None  # type: ignore[attr-defined]
        ri.input_processor_for = _identity_decorator  # type: ignore[attr-defined]
        ri.recurrent_kv_cache_managers = _identity_decorator  # type: ignore[attr-defined]
        ri.recurrent_state_dtypes = _identity_decorator  # type: ignore[attr-defined]
        ri.recurrent_state_specs = _identity_decorator  # type: ignore[attr-defined]
        ri.routes = _identity_decorator  # type: ignore[attr-defined]
        ri.step_contract_enabled = lambda *a, **k: False  # type: ignore[attr-defined]
        sys.modules["tensorrt_llm._torch.modeling_v2._features"].PrefillCudaGraph = SimpleNamespace(  # type: ignore[attr-defined]
            supported=lambda **k: (lambda cls: cls)
        )
        sys.modules["tensorrt_llm._torch.modeling_v2.catalog._op"].Arch = SimpleNamespace(  # type: ignore[attr-defined]
            SM_100=(10, 0), SM_103=(10, 3), SM_107=(10, 7)
        )
        sys.modules[
            "tensorrt_llm._torch.modeling_v2.catalog.attention.thop_attention"
        ].thop_attention = None  # type: ignore[attr-defined]
        sys.modules["tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm"].cublas_mm = None  # type: ignore[attr-defined]
        sys.modules["tensorrt_llm._torch.modeling_v2.catalog.comm.allgather"].allgather = None  # type: ignore[attr-defined]
        sys.modules[
            "tensorrt_llm._torch.modeling_v2.catalog.comm.allreduce"
        ].allreduce_group_args = lambda *a, **k: {}  # type: ignore[attr-defined]
        sys.modules[
            "tensorrt_llm._torch.modeling_v2.catalog.comm.reducescatter"
        ].reducescatter = None  # type: ignore[attr-defined]

        sys.modules[
            "tensorrt_llm._torch.configs.mistral_5_flash"
        ].Mistral5FlashConfig = SimpleNamespace(  # type: ignore[attr-defined]
            causal_lm_architecture="Mistral5FlashForCausalLM",
            conditional_generation_architecture="Mistral5FlashForConditionalGeneration",
            model_type="mistral_5_flash",
        )
        sys.modules[
            "tensorrt_llm._torch.pyexecutor.model_loader"
        ].effective_mamba_ssm_cache_dtype = (  # type: ignore[attr-defined]
            lambda mc, dt: torch.float32
        )

        rt_hooks = _exec("tensorrt_llm._torch.pyexecutor.runtime_hooks", _RUNTIME_HOOKS_PATH)
        archs = _exec(
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.archs",
            _ML5_DIR / "archs.py",
        )

        class _StubMistral5FlashCacheManager:
            def _num_ssm_states_per_typical_request(
                self, capacity: int, kv_cache_config: Any
            ) -> int:
                if not bool(getattr(kv_cache_config, "enable_block_reuse", False)):
                    return 1
                state_cfg = getattr(kv_cache_config, "mamba_state_config", None)
                interval = getattr(state_cfg, "periodic_snapshot_interval", None)
                num_snaps = (capacity // int(interval)) if (interval and int(interval) > 0) else 0
                return 1 + num_snaps

            def _build_cache_config(self, config: Any) -> Any:
                # Mirror MambaHybridCacheManagerV2._build_cache_config calling
                # _num_ssm_states_per_typical_request while kv_cache_manager_py_config is unset.
                cap = int(getattr(self.kv_cache_config, "avg_seq_len", None) or 65536)
                self._last_typical_ssm_states = self._num_ssm_states_per_typical_request(
                    cap, self.kv_cache_config
                )
                return config

        sys.modules[
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.cache_manager"
        ].Mistral5FlashCacheManager = _StubMistral5FlashCacheManager  # type: ignore[attr-defined]

        sm103_cm = _exec(
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.cache_manager",
            _ML5_DIR / "sm103_common" / "cache_manager.py",
        )
        _exec(
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.attention.lowm_topk",
            _ML5_DIR / "sm103_common" / "kernels" / "attention" / "lowm_topk.py",
        )
        sm103_b4_topk = _exec(
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.attention.sm103_b4_topk",
            _ML5_DIR / "sm103_common" / "kernels" / "attention" / "sm103_b4_topk.py",
        )

        class _StubBaseForCausalLM:
            runtime_hooks = None

        class _StubMultimodalBase:
            pass

        class _StubDecoderModel(torch.nn.Module):
            def __init__(self, model_config: Any = None) -> None:
                super().__init__()
                self.model_config = model_config

        mu_mod = sys.modules["tensorrt_llm._torch.models.modeling_utils"]
        mu_mod.DecoderModel = _StubDecoderModel  # type: ignore[attr-defined]
        mu_mod.DecoderModelForCausalLM = type("DecoderModelForCausalLM", (torch.nn.Module,), {})  # type: ignore[attr-defined]
        sys.modules["tensorrt_llm._torch.modules.logits_cast"].widen_logits_to_fp32 = (
            lambda x: x.float()
        )  # type: ignore[attr-defined]
        sys.modules["tensorrt_llm._torch.modules.logits_processor"].LogitsProcessor = type(
            "LogitsProcessor", (), {}
        )  # type: ignore[attr-defined]
        ms_mod = sys.modules["tensorrt_llm._torch.modules.multi_stream_utils"]
        ms_mod.do_multi_stream = lambda: False  # type: ignore[attr-defined]
        ms_mod.private_stream = lambda *a, **k: None  # type: ignore[attr-defined]
        ms_mod.with_multi_stream = lambda *a, **k: SimpleNamespace(  # type: ignore[attr-defined]
            __enter__=lambda s: None, __exit__=lambda s, *e: None
        )
        vp_mod = sys.modules["tensorrt_llm._torch.speculative.vocab_parallel"]
        vp_mod.is_vocab_sharded_lm_head = lambda lm_head: False  # type: ignore[attr-defined]
        vp_mod.key_exchange_takes = lambda ke, rows: False  # type: ignore[attr-defined]
        sys.modules["tensorrt_llm._torch.speculative.eagle3"].MTPEagleWorker = type(  # type: ignore[attr-defined]
            "MTPEagleWorker",
            (),
            {"_run_draft_forward": lambda self, *a, **k: None},
        )
        am_mod = sys.modules[
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.attention_metadata"
        ]
        am_mod.attention_step_args = lambda *a, **k: {}  # type: ignore[attr-defined]
        am_mod.generation_width = lambda *a, **k: 1  # type: ignore[attr-defined]
        idx_mod = sys.modules[
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.ops.attention.fp8_dsa_indexer"
        ]
        idx_mod.INDEXER_CACHE_BYTES_PER_TOKEN = 132  # type: ignore[attr-defined]
        idx_mod.DecodeLogitsWorkspace = object  # type: ignore[attr-defined]
        idx_mod.M5IndexerWeights = object  # type: ignore[attr-defined]
        idx_mod._use_split_radix_pdl = lambda dev: True  # type: ignore[attr-defined]
        idx_mod.align_decode_context_len = lambda n: n  # type: ignore[attr-defined]
        idx_mod.run_fp8_dsa_indexer = None  # type: ignore[attr-defined]
        idx_mod.warmup_radix_topk_decode = lambda *a, **k: None  # type: ignore[attr-defined]
        moe_base = sys.modules[
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.ops.moe.mxfp4_clamped_relu2"
        ]
        moe_base.MX_BLOCK_SIZE = 32  # type: ignore[attr-defined]
        moe_base.PackedMxfp4Experts = object  # type: ignore[attr-defined]
        moe_base.clamped_relu2 = lambda x, clamp_value=16.0: x  # type: ignore[attr-defined]
        moe_base.quantize_mxfp8_linear_ref = lambda x: (x, x)  # type: ignore[attr-defined]
        moe_base.run_mxfp4_clamped_relu2_moe = None  # type: ignore[attr-defined]

        ka = sys.modules[
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.attention"
        ]
        ka.DEFAULT_DENSE_KL_THRESHOLD = 2048  # type: ignore[attr-defined]
        ka.SM103_LOWM_TOPK_MAX_ROWS = 16  # type: ignore[attr-defined]
        ka.Sm103IndexerStepPlan = object  # type: ignore[attr-defined]
        ka.Sm103MtpIndexShareHelper = sm103_b4_topk.Sm103MtpIndexShareHelper  # type: ignore[attr-defined]
        ka.Sm103SparseMqaStepPlan = object  # type: ignore[attr-defined]
        ka.Sm103SparseMqaWorkspace = lambda: SimpleNamespace(ensure_capacity=lambda *a, **kw: None)  # type: ignore[attr-defined]
        ka.ensure_sm103_lowm_topk_workspace = lambda *a, **k: None  # type: ignore[attr-defined]
        ka.ensure_sm103_topk_aux_capacity = lambda *a, **k: (None, None)  # type: ignore[attr-defined]
        ka.is_sm103_b4_sparse_mqa_decode_enabled = lambda: True  # type: ignore[attr-defined]
        ka.is_sm103_b4_topk_enabled = lambda: True  # type: ignore[attr-defined]
        ka.is_sm103_indexer_8h_enabled = lambda: True  # type: ignore[attr-defined]
        ka.is_sm103_lowm_topk_enabled = lambda: True  # type: ignore[attr-defined]
        ka.pack_indexer_wk_w = lambda w: w  # type: ignore[attr-defined]
        ka.prepare_sm103_indexer_step_plan = lambda *a, **k: None  # type: ignore[attr-defined]
        ka.prepare_sm103_sparse_mqa_step_plan = lambda *a, **k: None  # type: ignore[attr-defined]
        ka.run_sm103_fp8_dsa_indexer = None  # type: ignore[attr-defined]
        ka.run_sm103_sparse_mqa_fp8_decode = None  # type: ignore[attr-defined]
        ka.run_sm103_sparse_mqa_fp8_prefill = None  # type: ignore[attr-defined]
        ka.sm103_sparse_mqa_prefill_enabled = lambda: True  # type: ignore[attr-defined]
        ka.warmup_decode_mqa_heads = lambda *a, **k: None  # type: ignore[attr-defined]
        ka.warmup_sm103_b4_topk = lambda *a, **k: {}  # type: ignore[attr-defined]

        km_rs = sys.modules[
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.moe.router_and_sort"
        ]
        km_rs.CLUSTER_MAX_ROWS = 16384  # type: ignore[attr-defined]
        km_rs.NUM_EXPERTS = 512  # type: ignore[attr-defined]
        km_rs.TOP_K_ACTUAL = 10  # type: ignore[attr-defined]
        km_rs.TOP_K_PAD = 12  # type: ignore[attr-defined]
        km_rs.fused_sigmoid_logit_bias_router = None  # type: ignore[attr-defined]
        km_rs.max_tiles_for = lambda *a, **k: 1  # type: ignore[attr-defined]
        km_rs.pad_topk_to_12 = None  # type: ignore[attr-defined]
        km_rs.run_runner_sort_512 = None  # type: ignore[attr-defined]
        km_pg = sys.modules[
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.moe.prefill_group_gemm"
        ]
        km_pg.probe_flashinfer_group_gemm_prefill = lambda *a, **k: False  # type: ignore[attr-defined]
        km_run = sys.modules[
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.moe.runner"
        ]
        km_run.EARLY_RELEASE_MAX_ROWS = 1024  # type: ignore[attr-defined]
        km_run.get_streamk_workspace = None  # type: ignore[attr-defined]
        km_run.is_sm103_cutedsl_moe_available = lambda *a, **k: False  # type: ignore[attr-defined]
        km_run.resolve_prefill_moe_backend = lambda *a, **k: "baseline"  # type: ignore[attr-defined]
        km_run.run_sm103_w4a8_clamped_relu2_moe = None  # type: ignore[attr-defined]
        km_run.sm103_moe_backend = lambda: "auto"  # type: ignore[attr-defined]
        km_run.sm103_moe_prefill_min_tokens = lambda: 2048  # type: ignore[attr-defined]
        w1 = sys.modules[
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.moe.w4a8_clamped_relu2_1cta"
        ]
        w1.DEFAULT_HIDDEN = 1536  # type: ignore[attr-defined]
        w1.KBLK = 128  # type: ignore[attr-defined]
        w1.MMA_M = 128  # type: ignore[attr-defined]
        w1.SF_VEC = 32  # type: ignore[attr-defined]
        w1.SUPPORTED_1CTA_N_TILES = (8, 16, 32, 64)  # type: ignore[attr-defined]
        w1.num_sms = lambda *a, **k: 152  # type: ignore[attr-defined]
        w1.run_w4a8_clamped_relu2_1cta = None  # type: ignore[attr-defined]
        w2 = sys.modules[
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.moe.w4a8_clamped_relu2_2cta"
        ]
        w2.PAIR_M = 256  # type: ignore[attr-defined]
        w2.SUPPORTED_2CTA_N_TILES = (64, 128, 256)  # type: ignore[attr-defined]
        w2.max_pair_ctas = lambda *a, **k: 76  # type: ignore[attr-defined]
        w2.run_w4a8_clamped_relu2_2cta = None  # type: ignore[attr-defined]

        _exec(
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.gemm.low_m_bf16",
            _ML5_DIR / "sm103_common" / "kernels" / "gemm" / "low_m_bf16.py",
        )
        kg = sys.modules[
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.gemm"
        ]
        kg.is_sm103_low_m_bf16_gemm_available = lambda *a, **k: False  # type: ignore[attr-defined]
        kg.sm103_low_m_bf16_gemm_enabled = lambda: False  # type: ignore[attr-defined]
        kg.warmup_ml5_low_m_bf16_tactics = lambda *a, **k: 0  # type: ignore[attr-defined]

        gdp_chunk = sys.modules[
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.ops.ssm.gdp_prefill_chunk"
        ]
        gdp_chunk.MIN_CHUNK_PREFILL_TOKENS = 4  # type: ignore[attr-defined]
        gdp_chunk._chunk_prefill_enabled = lambda: True  # type: ignore[attr-defined]

        _exec(
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.ops.dense_gemm",
            _ML5_DIR / "sm103_common" / "ops" / "dense_gemm.py",
        )
        _exec(
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.ops.mxfp8_dense",
            _ML5_DIR / "sm103_common" / "ops" / "mxfp8_dense.py",
        )
        _exec(
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.mxfp8_fused_quant",
            _ML5_DIR / "sm103_common" / "kernels" / "mxfp8_fused_quant.py",
        )
        _exec(
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.logits",
            _ML5_DIR / "sm103_common" / "logits.py",
        )
        sm103_views = _exec(
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.layer_views",
            _ML5_DIR / "sm103_common" / "layer_views.py",
        )
        _exec(
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.wide_residual",
            _ML5_DIR / "sm103_common" / "kernels" / "wide_residual.py",
        )
        sm103_mtp = _exec(
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.mtp",
            _ML5_DIR / "sm103_common" / "mtp.py",
        )

        # Load DEP modules directly from source.
        moe_a2a = _exec(
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep.kernels.comm.moe_a2a",
            _ML5_DIR / "mxfp4__sm_103__dep" / "kernels" / "comm" / "moe_a2a.py",
        )
        adp_rows_exchange = _exec(
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep.kernels.comm.adp_rows_exchange",
            _ML5_DIR / "mxfp4__sm_103__dep" / "kernels" / "comm" / "adp_rows_exchange.py",
        )
        ep_kernels = _exec(
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep.kernels.moe.ep_moe_fused",
            _ML5_DIR / "mxfp4__sm_103__dep" / "kernels" / "moe" / "ep_moe_fused.py",
        )
        ep_moe_fused = _exec(
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep.ops.ep_moe_fused",
            _ML5_DIR / "mxfp4__sm_103__dep" / "ops" / "ep_moe_fused.py",
        )
        adp_vocab_head = _exec(
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep.ops.adp_vocab_head",
            _ML5_DIR / "mxfp4__sm_103__dep" / "ops" / "adp_vocab_head.py",
        )
        dep_df = sys.modules[
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep.kernels.decode_fusions"
        ]
        dep_df.dep_decode_fusions_enabled = lambda: False  # type: ignore[attr-defined]
        dep_df.dep_fused_clamped_relu2 = None  # type: ignore[attr-defined]
        dep_df.dep_fused_router_top10 = None  # type: ignore[attr-defined]
        dep_w = sys.modules[
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep.weights"
        ]
        dep_w.load_checkpoint = lambda *a, **k: None  # type: ignore[attr-defined]
        dep_w.load_weights = lambda *a, **k: None  # type: ignore[attr-defined]
        dep_modeling = _exec(
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep.modeling",
            _ML5_DIR / "mxfp4__sm_103__dep" / "modeling.py",
        )
        sys.modules[
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.multimodal"
        ].Mistral5FlashMultimodalModel = _StubMultimodalBase  # type: ignore[attr-defined]
        dep_mm = _exec(
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep.multimodal",
            _ML5_DIR / "mxfp4__sm_103__dep" / "multimodal.py",
        )
        tep_causal_cls = type(
            "Mistral5FlashMxfp4Sm103TepForCausalLM", (sm103_views.Sm103BaseForCausalLM,), {}
        )
        sys.modules[
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__tep.modeling"
        ].Mistral5FlashMxfp4Sm103TepForCausalLM = tep_causal_cls  # type: ignore[attr-defined]
        sys.modules[
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__tep.weights"
        ] = SimpleNamespace(load_checkpoint=lambda *a, **k: None)  # type: ignore[assignment]
        tep_mm = _exec(
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__tep.multimodal",
            _ML5_DIR / "mxfp4__sm_103__tep" / "multimodal.py",
        )
        for mod_path, cls_name in (
            ("mxfp4__sm_10x__default.modeling", "Mistral5FlashMxfp4ForCausalLM"),
            ("mxfp4__sm_10x__default.multimodal", "Mistral5FlashMxfp4ForConditionalGenerationV2"),
        ):
            full = f"tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.{mod_path}"
            setattr(sys.modules[full], cls_name, type(cls_name, (), {}))

        routing = _exec(
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.routing",
            _ML5_DIR / "routing.py",
        )
        routing.NoTarget = _StubNoTarget  # type: ignore[attr-defined]

        return SimpleNamespace(
            has_bindings=False,
            Mistral5FlashConfig=None,
            NoTarget=_StubNoTarget,
            archs=archs,
            routing=routing,
            dep_modeling=dep_modeling,
            adp_rows_exchange=adp_rows_exchange,
            moe_a2a=moe_a2a,
            ep_kernels=ep_kernels,
            ep_moe_fused=ep_moe_fused,
            adp_vocab_head=adp_vocab_head,
            tep_causal_cls=tep_causal_cls,
            tep_vlm_cls=tep_mm.Mistral5FlashMxfp4Sm103TepForConditionalGenerationV2,
            dep_causal_cls=dep_modeling.Mistral5FlashMxfp4Sm103DepForCausalLM,
            dep_vlm_cls=dep_mm.Mistral5FlashMxfp4Sm103DepForConditionalGenerationV2,
            sm103_cm=sm103_cm,
            sm103_views=sm103_views,
            sm103_mtp=sm103_mtp,
            sm103_b4_topk=sm103_b4_topk,
            RuntimeHooks=rt_hooks.RuntimeHooks,
            class_runtime_hooks=rt_hooks.class_runtime_hooks,
            runtime_hooks_of=rt_hooks.runtime_hooks_of,
            LoadFormat=_StubLoadFormat,
            Mapping=_StubMapping,
            QuantAlgo=_StubQuantAlgo,
        )
    finally:
        for name, prev in saved.items():
            if prev is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev


M = _load_b7_1_modules()


def _make_routing_inputs(
    *,
    world_size: int = 4,
    enable_attention_dp: bool = True,
    moe_ep_size: int | None = None,
    moe_tp_size: int = 1,
    host_cache_size: int | None = None,
    disk_cache_size: int | None = None,
    disk_cache_path: str | None = None,
    disk_write_through: bool = False,
    block_reuse_config: Any = None,
    enable_block_reuse: bool = True,
    env_overrides: dict[str, str] | None = None,
    with_vision: bool = True,
) -> tuple[SimpleNamespace, SimpleNamespace]:
    vision_cfg = (
        SimpleNamespace(
            patch_size=14,
            spatial_merge_size=2,
            hidden_size=1024,
            num_attention_heads=16,
            mm_projector_id="patch_merge",
        )
        if with_vision
        else None
    )
    if M.Mistral5FlashConfig is not None:
        cfg: Any = M.Mistral5FlashConfig(vision_config=vision_cfg)
    else:
        cfg = SimpleNamespace(
            mxfp4_routed_experts=True,
            index_topk=2048,
            num_attention_heads=32,
            vocab_size=262144,
            gdp_num_heads=40,
            gdp_num_groups=40,
            intermediate_size=22528,
            moe_shared_expert_intermediate_size=7168,
            n_routed_experts=512,
            moe_intermediate_size=7168,
            residual_in_fp32=True,
            moe_router_bias_space="logit",
            gdp_g_clamp_value=20.0,
            gdp_key_head_dim=128,
            gdp_head_dim=64,
            gdp_conv_kernel=4,
            num_key_value_heads=1,
            head_dim=256,
            tie_word_embeddings=False,
            mlp_hidden_act="relu2",
            activation_clamp_value=16.0,
            wide_residual_learned_retention=True,
            moe_use_norm_before_up_proj=True,
            moe_shortcut_post_norm=False,
            block_types=("linear_attention", "shortcut_moe_attn"),
            vision_config=vision_cfg,
        )
    ep = world_size if moe_ep_size is None else moe_ep_size
    mapping = M.Mapping(
        world_size=world_size,
        rank=0,
        gpus_per_node=min(world_size, 4),
        tp_size=world_size,
        pp_size=1,
        moe_ep_size=ep,
        moe_tp_size=moe_tp_size,
        enable_attention_dp=enable_attention_dp,
    )
    model_cfg = SimpleNamespace(
        pretrained_config=cfg,
        mapping=mapping,
        torch_dtype=torch.bfloat16,
        quant_config=SimpleNamespace(quant_algo=M.QuantAlgo.W4A16_MXFP4, kv_cache_quant_algo=None),
        spec_config=None,
        lora_config=None,
        allreduce_strategy=None,
        disable_mm_encoder=False,
    )
    kv_cache_cfg = SimpleNamespace(
        dtype="fp8",
        max_attention_window=None,
        host_cache_size=host_cache_size,
        disk_cache_size=disk_cache_size,
        disk_cache_path=disk_cache_path,
        disk_write_through=disk_write_through,
        block_reuse_config=block_reuse_config,
        enable_block_reuse=enable_block_reuse,
        enable_kv_pool_rebalance=False,
        mamba_ssm_cache_dtype="float32",
        mamba_ssm_stochastic_rounding=False,
    )
    llm_args = SimpleNamespace(
        attn_backend="TRTLLM",
        torch_compile_config=None,
        load_format=M.LoadFormat.AUTO,
        lora_config=None,
        allreduce_strategy=None,
        cache_transceiver_config=None,
        kv_cache_config=kv_cache_cfg,
        enable_locality_domains=False,
        disable_mm_encoder=False,
        env_overrides=env_overrides or {},
    )
    return model_cfg, llm_args


def _ensure_loader_stub(monkeypatch: pytest.MonkeyPatch) -> None:
    if not M.has_bindings:
        fake_loader = types.ModuleType("tensorrt_llm._torch.pyexecutor.model_loader")
        fake_loader.effective_mamba_ssm_cache_dtype = lambda mc, dt: torch.float32  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "tensorrt_llm._torch.pyexecutor.model_loader", fake_loader)


# ---------------------------------------------------------------------------
# 1. Grace Host KV (>180 -> 320 GiB, 192 GiB Default) & NVMe Disk KV Pass-Through
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("adp", [False, True], ids=["tep", "dep"])
def test_nvme_disk_cache_and_block_reuse_config_passthrough_on_sm103(
    monkeypatch: pytest.MonkeyPatch, adp: bool
) -> None:
    """SM103 targets admit disk_cache_* and block_reuse_config without stripping; default rejects disk offload."""
    _ensure_loader_stub(monkeypatch)
    routing = M.routing
    archs = M.archs
    sm103_cm = M.sm103_cm
    monkeypatch.delenv(routing.SM103_TARGET_ENV, raising=False)

    disk_bytes = 2048 * (1 << 30)  # 2 TiB NVMe tier
    host_bytes = 256 * (1 << 30)  # 256 GiB Grace Host tier
    brc = SimpleNamespace(
        policy="per_conversation",
        enable_branch_snapshot=True,
        drop_extended_turns=True,
    )
    mc, la = _make_routing_inputs(
        world_size=4,
        enable_attention_dp=adp,
        host_cache_size=host_bytes,
        disk_cache_size=disk_bytes,
        disk_cache_path="/tmp/nvme_kv",
        disk_write_through=True,
        block_reuse_config=brc,
    )
    target_key, has_vision = routing._route_target_kind(mc, la, archs.SM_103)
    assert target_key == ("sm103_dep" if adp else "sm103_tep")
    assert has_vision is True
    assert la.kv_cache_config.disk_cache_size == disk_bytes
    assert la.kv_cache_config.disk_cache_path == "/tmp/nvme_kv"
    assert la.kv_cache_config.disk_write_through is True
    assert la.kv_cache_config.block_reuse_config is brc

    # Cloning kv_cache_config with updated host_cache_size preserves ALL disk & block_reuse fields verbatim.
    cloned = sm103_cm._clone_kv_cache_config_with_host_cache_size(
        la.kv_cache_config, 192 * (1 << 30)
    )
    assert cloned.host_cache_size == 192 * (1 << 30)
    assert cloned.disk_cache_size == disk_bytes
    assert cloned.disk_cache_path == "/tmp/nvme_kv"
    assert cloned.disk_write_through is True
    assert cloned.block_reuse_config is brc

    # Baseline SM100/SM107 and SM103 default A/B mode MUST reject disk_cache_size > 0 cleanly.
    for cap, env_ovr in (
        (archs.SM_100, None),
        (archs.SM_107, None),
        (archs.SM_103, {routing.SM103_TARGET_ENV: "default"}),
    ):
        mc_bad, la_bad = _make_routing_inputs(
            world_size=4,
            enable_attention_dp=adp,
            host_cache_size=0,
            disk_cache_size=disk_bytes,
            disk_cache_path="/tmp/nvme_kv",
            env_overrides=env_ovr,
        )
        with pytest.raises(M.NoTarget, match="disk offload"):
            routing._route_target_kind(mc_bad, la_bad, cap)


# ---------------------------------------------------------------------------
# 2. RuntimeHooks SM103 & Individual Rollback Toggles + VLM Exposure
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 3. SM103 DEP16 (world_size=16) End-to-End Hardening & Geometry Verification
# ---------------------------------------------------------------------------


def test_dep16_end_to_end_routing_a2a_geometry_and_vocab_sharding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify full world_size=16 ((16, True, 1, 16)) readiness across routing, A2A, MoE & vocab head."""
    _ensure_loader_stub(monkeypatch)
    routing = M.routing
    archs = M.archs
    moe_a2a = M.moe_a2a
    adp_rows_exchange = M.adp_rows_exchange
    ep_kernels = M.ep_kernels
    ep_moe_fused = M.ep_moe_fused
    adp_vocab_head = M.adp_vocab_head
    dep_modeling = M.dep_modeling
    monkeypatch.setenv(routing.SM103_TARGET_ENV, "auto")

    # 1. Routing admits (16, True, 1, 16) with Grace host + NVMe disk KV on SM103 -> sm103_dep.
    mc16, la16 = _make_routing_inputs(
        world_size=16,
        enable_attention_dp=True,
        moe_ep_size=16,
        moe_tp_size=1,
        host_cache_size=256 * (1 << 30),
        disk_cache_size=1024 * (1 << 30),
        disk_cache_path="/tmp/nvme_dep16",
    )
    target_key, has_vision = routing._route_target_kind(mc16, la16, archs.SM_103)
    assert target_key == "sm103_dep"
    assert has_vision is True

    # 2. A2A workspace, control flag table, MAX_WORLD, EPR=512//16=32, and chunking for W=16.
    assert moe_a2a.MAX_WORLD == 16
    assert adp_rows_exchange.MAX_WORLD >= 16
    assert moe_a2a.DFLAGS + 16 <= moe_a2a.CALL_WORD
    assert (moe_a2a.DONE_FLAGS + 16 * moe_a2a.FLAG_STRIDE) * 4 <= moe_a2a.FLAGS_BYTES
    assert (adp_rows_exchange.RFLAGS + 16) * 4 <= adp_rows_exchange.FLAGS_BYTES

    mapping16 = M.Mapping(
        world_size=16,
        rank=15,
        gpus_per_node=4,
        tp_size=16,
        pp_size=1,
        moe_ep_size=16,
        moe_tp_size=1,
        enable_attention_dp=True,
    )
    assert moe_a2a.push_a2a_geometry_serves(mapping16) is True
    assert ep_kernels.default_dispatch_groups(16) == 4
    assert 16 % ep_kernels.default_dispatch_groups(16) == 0

    max_tok_16 = ep_moe_fused.default_push_a2a_max_tokens(16)
    assert max_tok_16 == 512
    assert 16 * max_tok_16 <= ep_moe_fused.MAX_DISPATCH_ROWS  # 8192 <= 16384
    offsets16, total16 = moe_a2a.compute_workspace_layout(16, max_tok_16)
    assert all(off % (1 << 16) == 0 for off in offsets16)
    assert 20 * (1 << 20) <= total16 <= 32 * (1 << 20)  # ~28.0 MiB/GPU

    # 512 // 16 = 32 local experts/rank -> exact power-of-two shift epr_log2=5 & GB300 tile selection.
    assert moe_a2a.ML5_NUM_EXPERTS // 16 == 32
    assert (32 & 31) == 0
    assert ep_moe_fused.choose_dep_push_n_tile(16 * 128, 32, 7168) == (256, True)
    assert ep_moe_fused.choose_dep_push_n_tile(16 * 16, 32, 7168) == (32, False)
    assert ep_moe_fused.choose_dep_push_n_tile(16 * 1, 32, 7168) == (8, False)

    # 3. DEP16 vocab sharding: 262144 // 16 = 16384 (16B-aligned: 16384 * 4 = 65536 B % 16 == 0).
    assert adp_vocab_head.ML5_VOCAB_SIZE // 16 == 16384
    assert ((adp_vocab_head.ML5_VOCAB_SIZE // 16) * 4) % 16 == 0
    assert adp_vocab_head.is_adp_head_geometry_supported(
        16, adp_vocab_head.ML5_HIDDEN_SIZE, adp_vocab_head.ML5_VOCAB_SIZE, require_fp32_return=True
    )
    assert adp_vocab_head.verify_fp32_max_padded(16) == 96
    assert (
        adp_vocab_head.select_adp_head_mode(
            stage="draft",
            world=16,
            padded=192,
            hidden=5632,
            vocab=262144,
            is_greedy=True,
            group_greedy_safe=True,
            enabled=True,
            has_workspace=True,
        )
        == adp_vocab_head.MODE_SHARD_ARGMAX
    )
    assert (
        adp_vocab_head.select_adp_head_mode(
            stage="verify",
            world=16,
            padded=256,
            hidden=5632,
            vocab=262144,
            is_greedy=True,
            group_greedy_safe=True,
            enabled=True,
            has_workspace=True,
        )
        == adp_vocab_head.MODE_SHARD_ARGMAX
    )
    assert (
        adp_vocab_head.select_adp_head_mode(
            stage="verify",
            world=16,
            padded=96,
            hidden=5632,
            vocab=262144,
            is_greedy=False,
            group_greedy_safe=False,
            enabled=True,
            has_workspace=True,
        )
        == adp_vocab_head.MODE_SHARD_FP32
    )
    assert (
        adp_vocab_head.select_adp_head_mode(
            stage="verify",
            world=16,
            padded=97,
            hidden=5632,
            vocab=262144,
            is_greedy=False,
            group_greedy_safe=False,
            enabled=True,
            has_workspace=True,
        )
        == adp_vocab_head.MODE_LOCAL
    )

    # 4. 16-rank CPU numerical parity for ADP vocab-parallel argmax & FP32 logits (incl. uneven & 0-row ranks).
    torch.manual_seed(2026)
    h_dim, vocab = 64, 512  # 512 // 16 = 32 (32 * 4 = 128 B % 16 == 0)
    weight = torch.randn((vocab, h_dim), dtype=torch.bfloat16)
    counts = [0, 4, 1, 8, 0, 3, 2, 5, 4, 0, 6, 1, 2, 3, 0, 7]
    per_rank_h = [torch.randn((n, h_dim), dtype=torch.bfloat16) for n in counts]
    got_toks = adp_vocab_head.simulate_adp_vocab_argmax_cpu(per_rank_h, weight)
    got_fp32 = adp_vocab_head.simulate_adp_vocab_fp32_logits_cpu(per_rank_h, weight)
    for r, h in enumerate(per_rank_h):
        ref_fp32 = adp_vocab_head.local_replicated_fp32_logits(h, weight)
        ref_toks = adp_vocab_head.local_replicated_greedy_tokens(h, weight)
        assert torch.equal(got_toks[r], ref_toks)
        torch.testing.assert_close(got_fp32[r], ref_fp32, atol=1e-4, rtol=1e-4)

    # 5. Sm103DepMTPEagleWorker._verify_rows_per_rank exact agreement at world_size=16.
    gens16 = [2, 1, 0, 4, 2, 2, 1, 3, 0, 2, 1, 4, 2, 1, 0, 3]
    toks16 = [g * 4 for g in gens16]
    spec_meta = SimpleNamespace(
        is_ragged_verify=False,
        all_rank_num_seqs=gens16,
        all_rank_num_gens=gens16,
        all_rank_draft_lens=[3] * 16,
        all_rank_num_tokens=toks16,
        runtime_draft_len=3,
    )
    assert (
        dep_modeling.Sm103DepMTPEagleWorker._verify_rows_per_rank(
            spec_meta, None, mapping16, local_rows=toks16[15]
        )
        == toks16
    )

    # 6. Decoder construction with world_size=16, 512 experts -> 32 local experts/rank & full attention heads.
    if M.Mistral5FlashConfig is not None:
        tiny_cfg: Any = M.Mistral5FlashConfig(
            vocab_size=512,
            hidden_size=64,
            intermediate_size=128,
            num_attention_heads=4,
            num_key_value_heads=1,
            head_dim=64,
            hybrid_layer_pattern="M-*EME",
            gdp_num_heads=4,
            gdp_num_groups=4,
            gdp_num_householder=3,
            gdp_head_dim=16,
            gdp_key_head_dim=32,
            gdp_conv_kernel=4,
            wide_residual_num_streams=3,
            index_topk=16,
            index_n_heads=2,
            index_head_dim=16,
            n_routed_experts=512,
            num_experts_per_tok=10,
            moe_intermediate_size=128,
            n_shared_experts=1,
            moe_shared_expert_intermediate_size=128,
            moe_latent_size=64,
            mtp_num_hidden_layers=1,
            num_nextn_predict_layers=3,
            mtp_depth=3,
            vision_config=None,
            torch_dtype=torch.bfloat16,
        )
    else:
        tiny_cfg = SimpleNamespace(
            vocab_size=512,
            hidden_size=64,
            intermediate_size=128,
            num_attention_heads=4,
            num_key_value_heads=1,
            head_dim=64,
            block_types=("linear_attention", "shortcut_moe_attn", "mlp"),
            index_sharing=(None, "full", None),
            rms_norm_eps=1e-6,
            wide_residual_num_streams=3,
            wide_residual_retention_max_forget=0.1,
            activation_clamp_value=16.0,
            index_topk=16,
            index_n_heads=2,
            index_head_dim=16,
            indexer_norm_eps=1e-6,
            gdp_num_heads=4,
            gdp_num_groups=4,
            gdp_num_householder=3,
            gdp_head_dim=16,
            gdp_key_head_dim=32,
            gdp_conv_kernel=4,
            gdp_norm_eps=1e-6,
            gdp_g_clamp_value=20.0,
            gdp_conv_section_widths=(128, 128, 64),
            n_routed_experts=512,
            num_experts_per_tok=10,
            routed_scaling_factor=1.0,
            moe_router_bias_space="logit",
            moe_intermediate_size=128,
            moe_shared_expert_intermediate_size=128,
            moe_latent_size=64,
            mtp_num_hidden_layers=1,
            vision_config=None,
        )
    dec_cfg = SimpleNamespace(
        pretrained_config=tiny_cfg,
        mapping=mapping16,
        torch_dtype=torch.bfloat16,
        spec_config=None,
        disable_mm_encoder=True,
        allreduce_strategy=None,
        quant_config=None,
        quant_config_dict=None,
        max_batch_size=64,
        max_num_tokens=4096,
    )
    dec16 = dep_modeling.Mistral5FlashSm103DepDecoder(dec_cfg)
    assert dec16.local_experts == 32
    assert dec16.moe_ep_size == 16
    assert dec16.moe_tp_size == 1
    assert dec16.tp_size == 1  # ADP keeps local attention/dense unsharded
    assert dec16._ep_moe_fused is not None
    assert dec16._ep_moe_fused.world == 16
    assert dec16._ep_moe_fused.max_tokens == 512


# ---------------------------------------------------------------------------
# 4. MTPIndexShare Toggle, >=640 Buffer Pre-Sizing & Step-0 -> Steps-1..2 Parity
# ---------------------------------------------------------------------------


def test_b7_1_cbts_family_isolation() -> None:
    """Ensure all SM103 edits preserve CBTS family isolation and zero cross-family imports."""
    ci_path = (
        _REPO_ROOT
        / "tests"
        / "unittest"
        / "_torch"
        / "modeling_v2"
        / "test_modeling_v2_ci_selection.py"
    )
    spec = importlib.util.spec_from_file_location("_b7_1_ci_sel", ci_path)
    assert spec is not None and spec.loader is not None
    ci_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ci_mod)
    ci_mod.test_families_do_not_reach_each_other(_REPO_ROOT)
    ci_mod.test_only_routing_reaches_into_targets(_REPO_ROOT)

    # Verify zero non-constexpr module globals in new Triton kernel in cache_manager.py.
    cm_src = (_ML5_DIR / "sm103_common" / "cache_manager.py").read_text(encoding="utf-8")
    tree = ast.parse(cm_src)
    mod_globals = set()
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            for tgt in stmt.targets:
                if isinstance(tgt, ast.Name):
                    mod_globals.add(tgt.id)
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            mod_globals.add(stmt.target.id)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_sm103_spec_offsets_add_kernel":
            assigned = {a.arg for a in node.args.args}
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                    assigned.add(sub.id)
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                    if sub.id in mod_globals and sub.id not in assigned:
                        raise AssertionError(
                            f"_sm103_spec_offsets_add_kernel references module global {sub.id}"
                        )
