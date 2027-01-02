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
"""CPU unit tests for SM103 Track 1 (B4-KV1 Grace Host Offload + SSM Endpoint Priority +
Subagent Prefix ADP Router) and B4-HOOK (RuntimeHooks fast paths + spec_decode_fast_paths).

Runs cleanly both with full ``tensorrt_llm.bindings`` AND on pure-Python CPU hosts without
compiled C++ extensions (matching ``test_sm103_midchunk_gdp.py``).
"""

from __future__ import annotations

import ast
import importlib.util
import sys
import types
from dataclasses import dataclass, fields
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[7]
_ML5_DIR = _REPO_ROOT / "tensorrt_llm" / "_torch" / "modeling_v2" / "models" / "mistral_5_flash"
_ROUTING_PATH = _ML5_DIR / "routing.py"
_ARCHS_PATH = _ML5_DIR / "archs.py"
_CACHE_MANAGER_PATH = _ML5_DIR / "sm103_common" / "cache_manager.py"
_ADP_ROUTER_PATH = _ML5_DIR / "sm103_common" / "adp_router.py"
_MTP_PATH = _ML5_DIR / "sm103_common" / "mtp.py"
_LAYER_VIEWS_PATH = _ML5_DIR / "sm103_common" / "layer_views.py"
_RUNTIME_HOOKS_PATH = _REPO_ROOT / "tensorrt_llm" / "_torch" / "pyexecutor" / "runtime_hooks.py"
_ENGINE_ADP_ROUTER_PATH = (
    _REPO_ROOT / "tensorrt_llm" / "_torch" / "pyexecutor" / "scheduler" / "adp_router.py"
)


class _FallbackAttnLifeCycle:
    def __init__(
        self,
        window_size: int | None = None,
        num_sink_blocks: int = 0,
        reuse_policy: Any = None,
    ) -> None:
        self.window_size = window_size
        self.num_sink_blocks = num_sink_blocks
        self.reuse_policy = reuse_policy


_FallbackAttnLifeCycle.__name__ = "AttnLifeCycle"


class _StubMambaLifeCycle:
    pass


_F5_MODS: dict[str, Any] = {}


def _load_b4_modules():
    """Import B4 modules normally when bindings exist, else standalone with minimal stubs."""
    try:
        from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash import archs, routing
        from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.cache_manager import (
            Mistral5FlashCacheManager,
        )
        from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common import (
            adp_router as sm103_adp,
        )
        from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common import (
            cache_manager as sm103_cm,
        )
        from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common import (
            layer_views as sm103_layer_views,
        )
        from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common import (
            logits as sm103_logits,
        )
        from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common import (
            mtp as sm103_mtp,
        )
        from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.gemm import (
            low_m_bf16 as sm103_low_m_bf16,
        )
        from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.ssm import (
            gdp_decode_tep_v2 as sm103_gdp_v2,
        )

        _F5_MODS.update(low_m_bf16=sm103_low_m_bf16, gdp_v2=sm103_gdp_v2, logits=sm103_logits)
        from tensorrt_llm._torch.pyexecutor.runtime_hooks import (
            RuntimeHooks,
            class_runtime_hooks,
            runtime_hooks_of,
        )
        from tensorrt_llm._torch.pyexecutor.scheduler.adp_router import ConversationAwareADPRouter
        from tensorrt_llm.runtime.kv_cache_manager_v2 import AttnLifeCycle

        return (
            True,
            archs,
            routing,
            Mistral5FlashCacheManager,
            sm103_cm,
            sm103_adp,
            sm103_mtp,
            sm103_layer_views,
            RuntimeHooks,
            class_runtime_hooks,
            runtime_hooks_of,
            ConversationAwareADPRouter,
            AttnLifeCycle,
        )
    except (ModuleNotFoundError, ImportError, RuntimeError) as exc:
        msg = str(exc)
        if not any(
            marker in msg
            for marker in (
                "tensorrt_llm.bindings",
                "No module named 'tensorrt_llm'",
                "No module named 'nvtx'",
                "libmpi",
            )
        ):
            raise

    def _exec_from_path(mod_name: str, path: Path) -> types.ModuleType:
        spec = importlib.util.spec_from_file_location(mod_name, path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = module
        spec.loader.exec_module(module)
        return module

    runtime_hooks_mod = _exec_from_path("_b4_runtime_hooks", _RUNTIME_HOOKS_PATH)
    RuntimeHooks = runtime_hooks_mod.RuntimeHooks
    class_runtime_hooks = runtime_hooks_mod.class_runtime_hooks
    runtime_hooks_of = runtime_hooks_mod.runtime_hooks_of

    class _StubMistral5FlashCacheManager:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.kv_cache_config = kwargs.get("kv_cache_config")
            self.mapping = kwargs.get("mapping")
            self.enable_block_reuse = bool(kwargs.get("enable_block_reuse", True))
            self.is_draft = bool(kwargs.get("is_draft", False))
            self.local_num_mamba_layers = int(kwargs.get("local_num_mamba_layers", 40))
            self.tokens_per_block = int(kwargs.get("tokens_per_block", 64))
            self._branch_snapshot_points: dict[int, int] = kwargs.get("branch_snapshot_points", {})
            self._waiter_snapshot_points: dict[int, set[int]] = kwargs.get(
                "waiter_snapshot_points", {}
            )
            self._expanded_kv_cache_config: Any = None

        def _context_priority_callback(self, req: Any) -> Any:
            return None

        def expand_from_estimation(self, kv_cache_config: Any, *, max_seq_len: int) -> bool:
            self._expanded_kv_cache_config = kv_cache_config
            self.max_seq_len = max_seq_len
            return True

    # Load real ConversationAwareADPRouter from repo source with minimal bindings stubs.
    saved: dict[str, Any] = {}
    stub_names = [
        "tensorrt_llm",
        "tensorrt_llm._utils",
        "tensorrt_llm.logger",
        "tensorrt_llm.bindings",
        "tensorrt_llm.bindings.executor",
        "tensorrt_llm.functional",
        "tensorrt_llm.llmapi",
        "tensorrt_llm.llmapi.llm_args",
        "tensorrt_llm.quantization",
        "tensorrt_llm.quantization.mode",
        "tensorrt_llm.runtime",
        "tensorrt_llm.runtime.kv_cache_manager_v2",
        "tensorrt_llm._torch",
        "tensorrt_llm._torch.configs",
        "tensorrt_llm._torch.configs.mistral_5_flash",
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
        "tensorrt_llm._torch.modeling_v2._router_index",
        "tensorrt_llm._torch.modeling_v2.catalog",
        "tensorrt_llm._torch.modeling_v2.catalog._op",
        "tensorrt_llm._torch.modeling_v2.catalog.attention",
        "tensorrt_llm._torch.modeling_v2.catalog.attention.thop_attention",
        "tensorrt_llm._torch.modeling_v2.catalog.comm",
        "tensorrt_llm._torch.modeling_v2.catalog.comm.allgather",
        "tensorrt_llm._torch.modeling_v2.catalog.gemm",
        "tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm",
        "tensorrt_llm._torch.modeling_v2.models",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.archs",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.cache_manager",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.attention_metadata",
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
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.decode_elem_fusions",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.gemm",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.gemm.highbw_bf16_v2",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.gemm.low_m_bf16",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.moe",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.moe.router_and_sort",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.moe.runner",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.ssm",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.ssm.gdp_decode_tep_v2",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.ssm.gdp_promote_v3_tma",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.wide_residual",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.layer_views",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.logits",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.mtp",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.ops",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.ops.dense_gemm",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.ops.moe",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.ops.ssm",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.ops.ssm.gdp_prefill_chunk",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__tep",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__tep.modeling",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__tep.multimodal",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep.modeling",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep.multimodal",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_10x__default",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_10x__default.modeling",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_10x__default.multimodal",
    ]
    for name in stub_names:
        saved[name] = sys.modules.get(name)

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
        sys.modules["tensorrt_llm.bindings.executor"].RequestType = SimpleNamespace(  # type: ignore[attr-defined]
            REQUEST_TYPE_CONTEXT_AND_GENERATION=0,
            REQUEST_TYPE_CONTEXT_ONLY=1,
            REQUEST_TYPE_GENERATION_ONLY=2,
        )

        class _StubAllReduceStrategy:
            AUTO = "AUTO"
            NCCL = "NCCL"
            MNNVL = "MNNVL"

        sys.modules["tensorrt_llm.functional"].AllReduceStrategy = _StubAllReduceStrategy  # type: ignore[attr-defined]

        class _StubLoadFormat:
            AUTO = "auto"
            DUMMY = "dummy"

        class _StubMTPDecodingConfig:
            pass

        sys.modules["tensorrt_llm.llmapi.llm_args"].LoadFormat = _StubLoadFormat  # type: ignore[attr-defined]
        sys.modules["tensorrt_llm.llmapi.llm_args"].MTPDecodingConfig = _StubMTPDecodingConfig  # type: ignore[attr-defined]

        class _StubQuantAlgo:
            W4A16_MXFP4 = "W4A16_MXFP4"
            FP8 = "FP8"
            NVFP4 = "NVFP4"

        sys.modules["tensorrt_llm.quantization.mode"].QuantAlgo = _StubQuantAlgo  # type: ignore[attr-defined]

        class _StubNoTarget(Exception):
            pass

        def _identity_decorator(*a, **k):
            return lambda fn: fn

        router_index = sys.modules["tensorrt_llm._torch.modeling_v2._router_index"]
        router_index.NoTarget = _StubNoTarget  # type: ignore[attr-defined]
        router_index.engine_kv_cache_quant_algo = lambda mc, la: None  # type: ignore[attr-defined]
        router_index.input_processor_for = _identity_decorator  # type: ignore[attr-defined]
        router_index.recurrent_kv_cache_managers = _identity_decorator  # type: ignore[attr-defined]
        router_index.recurrent_state_dtypes = _identity_decorator  # type: ignore[attr-defined]
        router_index.recurrent_state_specs = _identity_decorator  # type: ignore[attr-defined]
        router_index.routes = _identity_decorator  # type: ignore[attr-defined]
        sys.modules["tensorrt_llm._torch.modeling_v2.catalog._op"].Arch = SimpleNamespace(  # type: ignore[attr-defined]
            SM_100=(10, 0), SM_103=(10, 3), SM_107=(10, 7)
        )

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

        # Target class sentinels for routing verification.
        for mod_path, cls_name in (
            ("mxfp4__sm_103__tep.modeling", "Mistral5FlashMxfp4Sm103TepForCausalLM"),
            (
                "mxfp4__sm_103__tep.multimodal",
                "Mistral5FlashMxfp4Sm103TepForConditionalGenerationV2",
            ),
            ("mxfp4__sm_103__dep.modeling", "Mistral5FlashMxfp4Sm103DepForCausalLM"),
            (
                "mxfp4__sm_103__dep.multimodal",
                "Mistral5FlashMxfp4Sm103DepForConditionalGenerationV2",
            ),
            ("mxfp4__sm_10x__default.modeling", "Mistral5FlashMxfp4ForCausalLM"),
            (
                "mxfp4__sm_10x__default.multimodal",
                "Mistral5FlashMxfp4ForConditionalGenerationV2",
            ),
        ):
            full = f"tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.{mod_path}"
            setattr(sys.modules[full], cls_name, type(cls_name, (), {}))

        kv_v2_rt = sys.modules["tensorrt_llm.runtime.kv_cache_manager_v2"]
        kv_v2_rt.DEFAULT_COLD_TIER_OFFLOAD_MIN_PRIORITY = 30  # type: ignore[attr-defined]
        kv_v2_rt.AttnLifeCycle = _FallbackAttnLifeCycle  # type: ignore[attr-defined]

        sys.modules["tensorrt_llm._torch.pyexecutor.runtime_hooks"] = runtime_hooks_mod
        sys.modules[
            "tensorrt_llm._torch.pyexecutor.llm_request"
        ].LlmRequestState = SimpleNamespace()  # type: ignore[attr-defined]
        sys.modules[
            "tensorrt_llm._torch.pyexecutor.request_utils"
        ].can_process_attention_dp_request = (  # type: ignore[attr-defined]
            lambda item, num_active, max_active: any(n < max_active for n in num_active)
        )
        sys.modules["tensorrt_llm._torch.pyexecutor.request_utils"].get_from_waiting_queue = (  # type: ignore[attr-defined]
            lambda *a, **k: []
        )

        @dataclass
        class _StubRankState:
            rank: int
            num_active_requests: int = 0
            num_active_tokens: int = 0

        sys.modules[
            "tensorrt_llm._torch.pyexecutor.scheduler.rank_state"
        ].RankState = _StubRankState  # type: ignore[attr-defined]
        sys.modules["tensorrt_llm._torch.pyexecutor.scheduler.rank_state"].RankIterStatsPayload = (  # type: ignore[attr-defined]
            object
        )

        engine_adp = _exec_from_path(
            "tensorrt_llm._torch.pyexecutor.scheduler.adp_router",
            _ENGINE_ADP_ROUTER_PATH,
        )
        ConversationAwareADPRouter = engine_adp.ConversationAwareADPRouter

        archs = _exec_from_path(
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.archs",
            _ARCHS_PATH,
        )
        routing = _exec_from_path(
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.routing",
            _ROUTING_PATH,
        )
        routing.NoTarget = _StubNoTarget  # type: ignore[attr-defined]

        sys.modules[
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.cache_manager"
        ].Mistral5FlashCacheManager = _StubMistral5FlashCacheManager  # type: ignore[attr-defined]

        sm103_adp = _exec_from_path(
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.adp_router",
            _ADP_ROUTER_PATH,
        )
        sm103_cm = _exec_from_path(
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.cache_manager",
            _CACHE_MANAGER_PATH,
        )

        # Stub minimal imports needed to load sm103_common/layer_views.py & mtp.py cleanly on CPU.
        router_index.step_contract_enabled = lambda *a, **k: False  # type: ignore[attr-defined]
        sys.modules[
            "tensorrt_llm._torch.modeling_v2.catalog.attention.thop_attention"
        ].thop_attention = None  # type: ignore[attr-defined]
        sys.modules["tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm"].cublas_mm = None  # type: ignore[attr-defined]
        mu_mod = sys.modules["tensorrt_llm._torch.models.modeling_utils"]
        mu_mod.DecoderModel = type("DecoderModel", (torch.nn.Module,), {})  # type: ignore[attr-defined]
        mu_mod.DecoderModelForCausalLM = type("DecoderModelForCausalLM", (torch.nn.Module,), {})  # type: ignore[attr-defined]
        sys.modules["tensorrt_llm._torch.modules.logits_processor"].LogitsProcessor = type(  # type: ignore[attr-defined]
            "LogitsProcessor", (), {}
        )
        vp_mod = sys.modules["tensorrt_llm._torch.speculative.vocab_parallel"]
        vp_mod.is_vocab_sharded_lm_head = lambda lm_head: False  # type: ignore[attr-defined]
        vp_mod.key_exchange_takes = lambda ke, rows: False  # type: ignore[attr-defined]

        ms_mod = sys.modules["tensorrt_llm._torch.modules.multi_stream_utils"]
        ms_mod.do_multi_stream = lambda: False  # type: ignore[attr-defined]
        ms_mod.private_stream = lambda *a, **k: None  # type: ignore[attr-defined]
        ms_mod.with_multi_stream = lambda *a, **k: types.SimpleNamespace(  # type: ignore[attr-defined]
            __enter__=lambda s: None, __exit__=lambda s, *e: None
        )

        class _StubMTPEagleWorker:
            def __init__(
                self,
                spec_config: Any,
                model_config: Any = None,
                use_separate_draft_kv_cache: bool = False,
                *,
                mapping: Any = None,
                key_exchange: Any = None,
                spec_decode_fast_paths: bool = False,
            ) -> None:
                self.spec_config = spec_config
                self.model_config = model_config
                self.mapping = mapping
                self.key_exchange = key_exchange
                self.spec_decode_fast_paths = spec_decode_fast_paths
                self.is_mtp_eagle = True
                self.guided_decoder = None
                self._uses_external_shared_target_kv = False
                self._promotion_stream = None
                self._promotion_done = None
                self._draft_takes_kept_rows = False

            def set_draft_model(self, draft_model: Any) -> None:
                self._draft_model = draft_model

        sys.modules["tensorrt_llm._torch.speculative.eagle3"].MTPEagleWorker = _StubMTPEagleWorker  # type: ignore[attr-defined]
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
        sys.modules[
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.ops.moe.mxfp4_clamped_relu2"
        ].run_mxfp4_clamped_relu2_moe = None  # type: ignore[attr-defined]

        ka_mod = sys.modules[
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.attention"
        ]
        ka_mod.DEFAULT_DENSE_KL_THRESHOLD = 2048  # type: ignore[attr-defined]
        ka_mod.SM103_LOWM_TOPK_MAX_ROWS = 16  # type: ignore[attr-defined]
        ka_mod.Sm103IndexerStepPlan = object  # type: ignore[attr-defined]
        ka_mod.Sm103MtpIndexShareHelper = lambda topk=2048, **k: SimpleNamespace(  # type: ignore[attr-defined]
            enabled=False, in_mtp_draft_loop=False, ensure_buffers=lambda *a, **kw: None
        )
        ka_mod.Sm103SparseMqaStepPlan = object  # type: ignore[attr-defined]
        ka_mod.Sm103SparseMqaWorkspace = lambda: SimpleNamespace(  # type: ignore[attr-defined]
            ensure_capacity=lambda *a, **kw: None
        )
        ka_mod.ensure_sm103_lowm_topk_workspace = lambda *a, **k: None  # type: ignore[attr-defined]
        ka_mod.ensure_sm103_topk_aux_capacity = lambda *a, **k: (None, None)  # type: ignore[attr-defined]
        ka_mod.is_sm103_b4_sparse_mqa_decode_enabled = lambda: True  # type: ignore[attr-defined]
        ka_mod.is_sm103_b4_topk_enabled = lambda: True  # type: ignore[attr-defined]
        ka_mod.is_sm103_indexer_8h_enabled = lambda: True  # type: ignore[attr-defined]
        ka_mod.is_sm103_lowm_topk_enabled = lambda: True  # type: ignore[attr-defined]
        ka_mod.pack_indexer_wk_w = lambda w: w  # type: ignore[attr-defined]
        ka_mod.prepare_sm103_indexer_step_plan = lambda *a, **k: None  # type: ignore[attr-defined]
        ka_mod.prepare_sm103_sparse_mqa_step_plan = lambda *a, **k: None  # type: ignore[attr-defined]
        ka_mod.run_sm103_fp8_dsa_indexer = None  # type: ignore[attr-defined]
        ka_mod.run_sm103_sparse_mqa_fp8_decode = None  # type: ignore[attr-defined]
        ka_mod.run_sm103_sparse_mqa_fp8_prefill = None  # type: ignore[attr-defined]
        ka_mod.sm103_sparse_mqa_prefill_enabled = lambda: True  # type: ignore[attr-defined]
        ka_mod.warmup_decode_mqa_heads = lambda *a, **k: None  # type: ignore[attr-defined]
        ka_mod.warmup_sm103_b4_topk = lambda *a, **k: {"lifted_split_radix": []}  # type: ignore[attr-defined]

        km_rs = sys.modules[
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.moe.router_and_sort"
        ]
        km_rs.NUM_EXPERTS = 512  # type: ignore[attr-defined]
        km_rs.TOP_K_PAD = 16  # type: ignore[attr-defined]
        km_run = sys.modules[
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.moe.runner"
        ]
        km_run.is_sm103_cutedsl_moe_available = lambda: False  # type: ignore[attr-defined]
        km_run.run_sm103_w4a8_clamped_relu2_moe = None  # type: ignore[attr-defined]
        km_run.sm103_moe_backend = lambda: "baseline"  # type: ignore[attr-defined]
        km_run.sm103_moe_prefill_min_tokens = lambda: 2048  # type: ignore[attr-defined]
        _m = sys.modules
        _ml5 = "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash"
        _m[f"{_ml5}.ops.moe.mxfp4_clamped_relu2"].resolve_mxfp4_moe_backend = lambda *a, **k: "ref"  # type: ignore[attr-defined]
        _m[f"{_ml5}.sm103_common.ops.moe"].sm103_w4a8_clamped_relu2_moe = None  # type: ignore[attr-defined]

        gdp_chunk_mod = sys.modules[
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.ops.ssm.gdp_prefill_chunk"
        ]
        gdp_chunk_mod.MIN_CHUNK_PREFILL_TOKENS = 4  # type: ignore[attr-defined]
        gdp_chunk_mod._chunk_prefill_enabled = lambda: True  # type: ignore[attr-defined]

        _exec_from_path(
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.gemm.highbw_bf16_v2",
            _ML5_DIR / "sm103_common" / "kernels" / "gemm" / "highbw_bf16_v2.py",
        )
        _F5_MODS["low_m_bf16"] = _exec_from_path(
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.gemm.low_m_bf16",
            _ML5_DIR / "sm103_common" / "kernels" / "gemm" / "low_m_bf16.py",
        )
        _F5_MODS["gdp_v2"] = _exec_from_path(
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.ssm.gdp_decode_tep_v2",
            _ML5_DIR / "sm103_common" / "kernels" / "ssm" / "gdp_decode_tep_v2.py",
        )
        _exec_from_path(
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.gemm",
            _ML5_DIR / "sm103_common" / "kernels" / "gemm" / "__init__.py",
        )
        _exec_from_path(
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.ops.dense_gemm",
            _ML5_DIR / "sm103_common" / "ops" / "dense_gemm.py",
        )

        wr = sys.modules[
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.wide_residual"
        ]
        wr.fast_rmsnorm = lambda x, w, eps: x  # type: ignore[attr-defined]

        def _stub_fused_add_pick_rmsnorm(x, attn_out, w, eps, pick_rows=None):
            res = x + attn_out
            if pick_rows is not None:
                res = res[pick_rows]
            return res, res

        wr.fused_add_pick_rmsnorm = _stub_fused_add_pick_rmsnorm  # type: ignore[attr-defined]
        _m["tensorrt_llm._torch.modules.logits_cast"].widen_logits_to_fp32 = lambda x: x.float()  # type: ignore[attr-defined]
        _m["tensorrt_llm._torch.modeling_v2.catalog.comm.allgather"].allgather = (
            lambda x, *a, **k: x
        )  # type: ignore[attr-defined]
        _F5_MODS["logits"] = _exec_from_path(
            f"{_ml5}.sm103_common.logits", _ML5_DIR / "sm103_common" / "logits.py"
        )
        de_mod = _m[f"{_ml5}.sm103_common.kernels.decode_elem_fusions"]
        de_mod.fused_add_rmsnorm = de_mod.fused_mtp_embed_dual_rmsnorm_kshard = None  # type: ignore[attr-defined]
        de_mod.sm103_fuse_decode_elem_enabled = lambda: False  # type: ignore[attr-defined]
        _m[f"{_ml5}.sm103_common.kernels.ssm.gdp_promote_v3_tma"].dep_gdp_promote_v3_enabled = (
            lambda: False
        )  # type: ignore[attr-defined]

        sm103_layer_views = _exec_from_path(
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.layer_views",
            _LAYER_VIEWS_PATH,
        )
        sm103_mtp = _exec_from_path(
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.mtp",
            _MTP_PATH,
        )
        return (
            False,
            archs,
            routing,
            _StubMistral5FlashCacheManager,
            sm103_cm,
            sm103_adp,
            sm103_mtp,
            sm103_layer_views,
            RuntimeHooks,
            class_runtime_hooks,
            runtime_hooks_of,
            ConversationAwareADPRouter,
            _FallbackAttnLifeCycle,
        )
    finally:
        # Keep sm103_common.adp_router registered only if not originally present? Restore cleanly.
        for name, orig in saved.items():
            if orig is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = orig


(
    _HAS_BINDINGS,
    archs,
    routing,
    Mistral5FlashCacheManager,
    sm103_cm,
    sm103_adp,
    sm103_mtp,
    sm103_layer_views,
    RuntimeHooks,
    class_runtime_hooks,
    runtime_hooks_of,
    ConversationAwareADPRouter,
    AttnLifeCycle,
) = _load_b4_modules()


def _make_routing_inputs(
    *,
    world_size: int = 4,
    enable_attention_dp: bool = False,
    host_cache_size: int | None = None,
    env_overrides: dict[str, str] | None = None,
    with_vision: bool = True,
) -> tuple[Any, Any]:
    cfg = SimpleNamespace(
        mxfp4_routed_experts=True,
        index_topk=2048,
        num_attention_heads=32,
        vocab_size=262144,
        gdp_num_heads=40,
        gdp_num_groups=40,
        intermediate_size=11264,
        moe_shared_expert_intermediate_size=7168,
        n_routed_experts=512,
        moe_intermediate_size=2048,
        residual_in_fp32=True,
        moe_router_bias_space="logit",
        gdp_g_clamp_value=20.0,
        gdp_key_head_dim=128,
        gdp_head_dim=64,
        gdp_conv_kernel=4,
        num_key_value_heads=1,
        head_dim=256,
        index_n_heads=8,
        index_head_dim=128,
        tie_word_embeddings=False,
        mlp_hidden_act="relu2",
        activation_clamp_value=7.0,
        wide_residual_learned_retention=True,
        moe_use_norm_before_up_proj=True,
        moe_shortcut_post_norm=False,
        block_types=("linear_attention", "shortcut_moe_attn"),
        vision_config=SimpleNamespace(
            patch_size=14,
            spatial_merge_size=2,
            hidden_size=1024,
            num_attention_heads=16,
            mm_projector_id="patch_merge",
        )
        if with_vision
        else None,
    )
    mapping = SimpleNamespace(
        world_size=world_size,
        tp_size=world_size,
        pp_size=1,
        attn_cp_size=1,
        enable_attention_dp=enable_attention_dp,
        moe_tp_size=1,
        moe_ep_size=world_size,
        enable_lm_head_tp_in_adp=False,
        dwdp_enabled=False,
    )
    model_cfg = SimpleNamespace(
        pretrained_config=cfg,
        mapping=mapping,
        torch_dtype=torch.bfloat16,
        quant_config=None,
        spec_config=None,
        lora_config=None,
        allreduce_strategy=None,
        disable_mm_encoder=False,
    )
    kv_cache_cfg = SimpleNamespace(
        dtype="fp8",
        max_attention_window=None,
        host_cache_size=host_cache_size,
        enable_kv_pool_rebalance=False,
        mamba_ssm_cache_dtype="float32",
        mamba_ssm_stochastic_rounding=False,
    )
    llm_args = SimpleNamespace(
        attn_backend="TRTLLM",
        torch_compile_config=None,
        load_format="auto",
        lora_config=None,
        allreduce_strategy=None,
        cache_transceiver_config=None,
        kv_cache_config=kv_cache_cfg,
        enable_locality_domains=False,
        disable_mm_encoder=False,
        env_overrides=env_overrides or {},
    )
    return model_cfg, llm_args


# ---------------------------------------------------------------------------
# 1. B4-KV1a — SM103-Only Grace Host-Offload Unlock & Safe Env Override Clamp
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
@pytest.mark.parametrize("adp", [False, True], ids=["tep", "dep"])
def test_routing_host_cache_unlocked_strictly_on_sm103_auto(
    monkeypatch: pytest.MonkeyPatch, adp: bool
) -> None:
    """SM103 admits host_cache_size > 0; SM100 and SM107 raise NoTarget."""
    if not _HAS_BINDINGS:
        # _validate_mistral_5_flash performs a deferred import of model_loader; stub on pure-CPU host.
        fake_loader = types.ModuleType("tensorrt_llm._torch.pyexecutor.model_loader")
        fake_loader.effective_mamba_ssm_cache_dtype = lambda mc, dt: torch.float32  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "tensorrt_llm._torch.pyexecutor.model_loader", fake_loader)
    host_160g = 160 * (1 << 30)
    mc, la = _make_routing_inputs(enable_attention_dp=adp, host_cache_size=host_160g)
    target_key, has_vision = routing._route_target_kind(mc, la, archs.SM_103)
    assert target_key == ("sm103_dep" if adp else "sm103_tep")
    assert has_vision is True

    for cap in (archs.SM_100, archs.SM_107):
        mc_bad, la_bad = _make_routing_inputs(
            enable_attention_dp=adp,
            host_cache_size=host_160g,
        )
        with pytest.raises(routing.NoTarget, match="host offload"):
            routing._route_target_kind(mc_bad, la_bad, cap)


# ---------------------------------------------------------------------------
# 2. B4-KV1b — Cold-Tier SSM Endpoint Priority Filter (_context_priority_callback)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 3. B4-KV1c — Subagent Prefix-Aware ADP Router (Sm103ConversationPrefixADPRouter)
# ---------------------------------------------------------------------------


class _FakeDist:
    def __init__(self, tp_size: int, rank_matches: dict[int, dict[int, int]]) -> None:
        self.tp_size = tp_size
        self.tp_rank = 0
        self.has_cp_helix = False
        self._rank_matches = rank_matches
        self.allgather_calls = 0

    def tp_allgather(self, local_matches: list[int]) -> list[list[int]]:
        self.allgather_calls += 1
        req_ids = [local_matches[i] for i in range(0, len(local_matches), 2)]
        result: list[list[int]] = []
        for rank in range(self.tp_size):
            payload: list[int] = []
            rmap = self._rank_matches.get(rank, {})
            for rid in req_ids:
                payload.extend([rid, rmap.get(rid, 0)])
            result.append(payload)
        return result


class _FakeKvManager:
    def __init__(self, matches_by_prefix_len: dict[int, int], *, enable_block_reuse: bool = True):
        self.enable_block_reuse = enable_block_reuse
        self._matches = matches_by_prefix_len
        self.probed_calls = 0

    def probe_prefix_match_length(
        self, input_tokens: Any, lora_task_id: Any = None, cache_salt: Any = None
    ) -> int:
        del lora_task_id, cache_salt
        self.probed_calls += 1
        return self._matches.get(len(input_tokens), 0)


def _make_req_item(req_id: int, conv_id: str | None, prompt_len: int) -> Any:
    tokens = np.arange(prompt_len, dtype=np.int32)
    req = SimpleNamespace(
        input_token_ids=tokens,
        num_input_tokens=prompt_len,
        py_conversation_params=SimpleNamespace(conversation_id=conv_id) if conv_id else None,
        py_scheduling_params=None,
        py_uncached_prefill_tokens=None,
        py_prompt_trimmed_prefix=0,
        lora_config=None,
        cache_salt=None,
    )
    return SimpleNamespace(id=req_id, num_input_tokens=prompt_len, request=req, child_req_ids=[])


# ---------------------------------------------------------------------------
# 4. B4-HOOK — RuntimeHooks Contract, Env Rollback & spec_decode_fast_paths
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 4b. Challenger Audit Regression Tests (B1, B2, M1, M2, M3, M4, L1, L2, L3)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 5. AST & Family Isolation Guards
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
def test_b4_files_have_zero_cross_family_or_default_target_imports() -> None:
    """Verify every modified/added B4 file keeps zero cross-family and zero default-target imports."""
    checked = [
        _ROUTING_PATH,
        _CACHE_MANAGER_PATH,
        _ADP_ROUTER_PATH,
        _MTP_PATH,
        _LAYER_VIEWS_PATH,
    ]
    for path in checked:
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert (
                        "modeling_v2.models." not in alias.name or "mistral_5_flash" in alias.name
                    )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if "modeling_v2.models." in mod:
                    assert "mistral_5_flash" in mod, f"{path} imports sibling family {mod}"
                if path != _ROUTING_PATH:
                    assert "mxfp4__sm_10x__default" not in mod, (
                        f"{path} must not import baseline target {mod}"
                    )


@pytest.mark.cpu_only
def test_all_runtime_hooks_fields_exist_in_engine_definition() -> None:
    """Verify RuntimeHooks field names used in get_sm103_runtime_hooks match runtime_hooks.py."""
    valid_fields = {f.name for f in fields(RuntimeHooks)}
    hooks = sm103_cm.get_sm103_runtime_hooks()
    for f in fields(hooks):
        assert f.name in valid_fields


@pytest.mark.cpu_only
def test_f5_pdl_env_resolved_once_and_draft_shared_head_is_immutable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F5: PDL env resolved once (not per launch) and draft shared head never mutated per step."""
    low_m_bf16 = _F5_MODS["low_m_bf16"]
    gdp_decode_tep_v2 = _F5_MODS["gdp_v2"]
    Sm103Fp32LogitsProcessor = _F5_MODS["logits"].Sm103Fp32LogitsProcessor
    Sm103TepDraftSharedHead = _F5_MODS["logits"].Sm103TepDraftSharedHead
    Sm103DraftModel = sm103_mtp.Sm103DraftModel

    pdl_before = low_m_bf16.sm103_low_m_bf16_pdl_enabled()
    gdp_pdl_before = gdp_decode_tep_v2.sm103_tep_gdp_v2_pdl_enabled()
    monkeypatch.setenv("TRTLLM_ENABLE_PDL", "0" if pdl_before else "1")
    assert low_m_bf16.sm103_low_m_bf16_pdl_enabled() == pdl_before
    assert gdp_decode_tep_v2.sm103_tep_gdp_v2_pdl_enabled() == gdp_pdl_before

    seen_kwargs: list[dict[str, Any]] = []

    class _RecordingBase(Sm103Fp32LogitsProcessor):
        def __init__(self) -> None:
            pass

        def __call__(
            self,
            hidden_states: Any,
            lm_head: Any,
            attn_metadata: Any,
            return_context_logits: bool = False,
            **kwargs: Any,
        ) -> Any:
            seen_kwargs.append(dict(kwargs))
            return hidden_states

    base = _RecordingBase()
    draft_model = Sm103DraftModel(
        core=types.SimpleNamespace(w={}), lm_head=object(), logits_processor=base
    )
    gather_head = draft_model.mtp_layers[0].shared_head
    assert isinstance(gather_head, Sm103TepDraftSharedHead)
    assert not hasattr(gather_head, "_greedy_draft_shard_mode")
    assert gather_head.gather_output is True

    shard_view = draft_model.for_step(gather_output=False)
    gather_view = draft_model.for_step(gather_output=True)
    assert gather_view is draft_model
    assert shard_view is not draft_model
    assert shard_view.mtp_layers[0].shared_head.gather_output is False
    assert draft_model.mtp_layers[0].shared_head.gather_output is True

    dummy = torch.zeros((2, 4), dtype=torch.bfloat16)
    shard_view.mtp_layers[0].shared_head(dummy, None, None, True)
    gather_view.mtp_layers[0].shared_head(dummy, None, None, True)
    assert seen_kwargs[0].get("gather_output") is False
    assert "gather_output" not in seen_kwargs[1]
    assert draft_model.mtp_layers[0].shared_head.gather_output is True
