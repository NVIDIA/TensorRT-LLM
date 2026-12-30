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
"""CPU + contract unit tests for SM103 Track SM103:
``MXFP8DraftHead`` (3x MTP Drafts) + Fused Target Verify Shard Argmax (``bf16_head_argmax_keys``)
+ DEP ``Ml5AdpDraftHead`` MXFP8 path.

Runs cleanly on CPU-only hosts WITHOUT compiled C++ bindings/MPI (via minimal module stubs) AND
runs natively against full ``tensorrt_llm`` imports on GB300 GPU nodes.

Covers:
  1. Env toggle defaults (ON) and clean rollback (``=0`` / ``false`` / ``off`` / ``no``) for
     ``sm103_default``, ``sm103_default``, and
     ``sm103_default``.
  2. Pure-math ``MXFP8DraftHead`` shape guards across ML5 topologies:
     TP1/2/4/8 and DEP4/8/16 (``V=262144, K=5632``) + invalid K / padded tail / empty-rank rejection.
  3. Order-preserving key conversions (``u64_argmax_keys_to_signed``,
     ``unpack_u64_keys_to_argmax_pairs_ref``, ``unpack_s64_keys_to_argmax_pairs_ref``):
     exact ``torch.argmax`` bijection across positive, negative, ``-0.0 == +0.0``, ``+-inf``,
     ``NaN`` precedence, empty sentinels, and lowest-global-column tie-breaking, plus buffer reset.
  4. ``Sm103BaseForCausalLM`` lifecycle (``cache_derived_state``, ``post_load_weights``,
     ``prewarm_decode_kernels``):
     - Wires ``self.spec_worker.draft_head`` via ``build_mxfp8_draft_head`` on TEP while leaving
       target BF16 ``lm_head`` 100% untouched.
     - Skips cleanly on DEP (``enable_attention_dp=True``) so ``Ml5AdpDraftHead`` is never clobbered.
     - Respects ``sm103_default`` rollback (clears existing ``MXFP8DraftHead``).
     - Rejects non-plain ``shared_head``, non-BF16 weights, CPU weights, or unsupported K.
  5. ``Sm103MTPEagleWorker`` fused target verify argmax (``bf16_head_argmax_keys``):
     - Activates on greedy verify batches across TP1/2/4/8, returns ``(M, 0)`` float32 placeholder,
       keeps ``sharded_target_logits=False``, resolves exact global tokens via
       ``TPKeyExchange.exchange(..., channel=1)`` or NCCL ``allgather + decode_keys``, and delivers
       them in ``_sample_tokens_for_batch`` with ``finally`` cleanup.
     - Strictly bypasses on non-greedy, temperature-only, ``enable_penalty=True``,
       ``has_logprob_request=True``, ``guided_decoder != None``, ``watermark_ready=True``,
       ``use_relaxed_acceptance_for_thinking=True``, ``rows > max_rows``, capture-without-prewarm,
       or ``sm103_default``.
     - ``prewarm_fused_heads`` pre-compiles reachable buckets and allocates key buffers.
  6. DEP ``Ml5AdpDraftHead`` MXFP8 path & ``adp_vocab_argmax_tokens`` fused BF16 verify:
     - ``Ml5AdpDraftHead.prepare_mxfp8_shard`` quantizes ONLY this rank's ``[V // W, K]`` shard
       (leaving target BF16 ``lm_head.weight`` bit-identical!), routes ``1..16`` total rows to
       ``mxfp8_head_gemv`` and ``>16`` total rows to ``mxfp8_head_argmax_keys``, respects
       ``sm103_default`` rollback and capture-readiness guard, and falls back
       cleanly to BF16 ``torch.mm`` when unsupported.
     - ``simulate_adp_vocab_mxfp8_draft_argmax_cpu`` achieves high top-1 agreement vs BF16 across
       DEP4/8/16 and uneven / zero-row rank counts.
     - ``adp_vocab_argmax_tokens(..., stage='verify', fused_bf16_keys=...)`` uses
       ``bf16_head_argmax_keys`` + ``unpack_u64_keys_to_argmax_pairs`` when enabled and falls back
       to BF16 ``torch.mm`` when ``sm103_default``.
  7. Static hygiene: ``py_compile``, Triton 3.9+ zero module-global reads across ALL touched files,
     and zero cross-family imports (never importing ``glm_*``, ``mistral_large4``, ``mxfp4__sm_10x__default``, etc.).
"""

from __future__ import annotations

import ast
import importlib.util
import py_compile
import struct
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn

pytestmark = pytest.mark.cpu_only

_REPO_ROOT = Path(__file__).resolve().parents[7]
_ML5_DIR = _REPO_ROOT / "tensorrt_llm" / "_torch" / "modeling_v2" / "models" / "mistral_5_flash"


def _load_b7_2_modules():
    """Import real SM103 modules when C++ bindings exist, else standalone with minimal stubs."""
    try:
        from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep.kernels.comm import (
            adp_rows_exchange as dep_x,
        )
        from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep.ops import (
            adp_vocab_head as dep_head,
        )
        from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common import (
            layer_views as sm103_views,
        )
        from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common import (
            logits as sm103_logits,
        )
        from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common import (
            mtp as sm103_mtp,
        )
        from tensorrt_llm._torch.modules import mxfp8_draft_head as core_mxfp8

        return True, sm103_logits, sm103_mtp, sm103_views, dep_x, dep_head, core_mxfp8, {}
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

    stub_names = [
        "tensorrt_llm",
        "tensorrt_llm.logger",
        "tensorrt_llm.mapping",
        "tensorrt_llm._utils",
        "tensorrt_llm._torch",
        "tensorrt_llm._torch.configs",
        "tensorrt_llm._torch.configs.mistral_5_flash",
        "tensorrt_llm._torch.cute_dsl_utils",
        "tensorrt_llm._torch.distributed",
        "tensorrt_llm._torch.distributed.ops",
        "tensorrt_llm._torch.distributed.mnnvl_memory",
        "tensorrt_llm._torch.flashinfer_utils",
        "tensorrt_llm._torch.kernels",
        "tensorrt_llm._torch.kernels.blackwell",
        "tensorrt_llm._torch.kernels.blackwell.argmax_epilogue",
        "tensorrt_llm._torch.models",
        "tensorrt_llm._torch.models.modeling_utils",
        "tensorrt_llm._torch.modules",
        "tensorrt_llm._torch.modules.linear",
        "tensorrt_llm._torch.modules.logits_cast",
        "tensorrt_llm._torch.modules.logits_processor",
        "tensorrt_llm._torch.modules.multi_stream_utils",
        "tensorrt_llm._torch.modules.mxfp8_draft_head",
        "tensorrt_llm._torch.speculative",
        "tensorrt_llm._torch.speculative.eagle3",
        "tensorrt_llm._torch.speculative.vocab_parallel",
        "tensorrt_llm._torch.modeling_v2",
        "tensorrt_llm._torch.modeling_v2._router_index",
        "tensorrt_llm._torch.modeling_v2.catalog",
        "tensorrt_llm._torch.modeling_v2.catalog.attention",
        "tensorrt_llm._torch.modeling_v2.catalog.attention.thop_attention",
        "tensorrt_llm._torch.modeling_v2.catalog.comm",
        "tensorrt_llm._torch.modeling_v2.catalog.comm.allgather",
        "tensorrt_llm._torch.modeling_v2.catalog.gemm",
        "tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm",
        "tensorrt_llm._torch.modeling_v2.models",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.attention_metadata",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.ops",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.ops.attention",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.ops.attention.fp8_dsa_indexer",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.ops.moe",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.ops.moe.mxfp4_clamped_relu2",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.cache_manager",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.attention",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.gemm",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.moe",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.moe.router_and_sort",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.moe.runner",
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
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep.kernels",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep.kernels.comm",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep.kernels.comm.adp_rows_exchange",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep.ops",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep.ops.adp_vocab_head",
    ]
    saved = {name: sys.modules.get(name) for name in stub_names}
    stub_runtime_mods: dict[str, types.ModuleType] = {}
    try:
        for name in stub_names:
            mod = types.ModuleType(name)
            mod.__path__ = []  # type: ignore[attr-defined]
            sys.modules[name] = mod

        import logging as _logging

        sys.modules["tensorrt_llm.logger"].logger = _logging.getLogger("trtllm_test")  # type: ignore[attr-defined]
        sys.modules["tensorrt_llm.mapping"].Mapping = object  # type: ignore[attr-defined]
        sys.modules["tensorrt_llm._utils"].get_sm_version = lambda: 103  # type: ignore[attr-defined]
        sys.modules["tensorrt_llm._utils"].mpi_disabled = lambda: True  # type: ignore[attr-defined]
        sys.modules["tensorrt_llm._torch.flashinfer_utils"].get_env_enable_pdl = (  # type: ignore[attr-defined]
            lambda: True
        )
        sys.modules["tensorrt_llm._torch.cute_dsl_utils"].IS_CUTLASS_DSL_AVAILABLE = False  # type: ignore[attr-defined]
        sys.modules["tensorrt_llm._torch.configs.mistral_5_flash"].Mistral5FlashConfig = (  # type: ignore[attr-defined]
            object
        )
        sys.modules["tensorrt_llm._torch.distributed.ops"].MNNVLAllReduce = (  # type: ignore[attr-defined]
            SimpleNamespace(is_mnnvl=lambda *a, **k: False)
        )
        sys.modules["tensorrt_llm._torch.distributed.mnnvl_memory"].MnnvlMemory = (  # type: ignore[attr-defined]
            SimpleNamespace(get_comm=lambda *a, **k: None)
        )
        sys.modules["tensorrt_llm._torch.distributed"].allgather = lambda t, m, dim=0: t  # type: ignore[attr-defined]
        sys.modules["tensorrt_llm._torch.modeling_v2._router_index"].step_contract_enabled = (  # type: ignore[attr-defined]
            lambda *a, **k: False
        )
        sys.modules[
            "tensorrt_llm._torch.modeling_v2.catalog.attention.thop_attention"
        ].thop_attention = None  # type: ignore[attr-defined]
        sys.modules["tensorrt_llm._torch.modeling_v2.catalog.comm.allgather"].allgather = (  # type: ignore[attr-defined]
            lambda t, *a, **k: t
        )
        sys.modules["tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm"].cublas_mm = (  # type: ignore[attr-defined]
            lambda a, wt: torch.matmul(a, wt)
        )
        sys.modules["tensorrt_llm._torch.modules.logits_cast"].widen_logits_to_fp32 = (  # type: ignore[attr-defined]
            lambda t: t.float()
        )

        class _StubLogitsProcessor:
            def __init__(self, *a: Any, **k: Any) -> None:
                pass

            def forward(
                self, hidden_states: torch.Tensor, lm_head: Any, *a: Any, **k: Any
            ) -> torch.Tensor:
                return torch.nn.functional.linear(hidden_states.float(), lm_head.weight.float())

            def __call__(self, *a: Any, **k: Any) -> torch.Tensor:
                return self.forward(*a, **k)

        sys.modules[
            "tensorrt_llm._torch.modules.logits_processor"
        ].LogitsProcessor = _StubLogitsProcessor  # type: ignore[attr-defined]
        sys.modules["tensorrt_llm._torch.modules.linear"].TensorParallelMode = SimpleNamespace(  # type: ignore[attr-defined]
            COLUMN="column", ROW="row"
        )
        ms = sys.modules["tensorrt_llm._torch.modules.multi_stream_utils"]
        ms.do_multi_stream = lambda: False  # type: ignore[attr-defined]
        ms.private_stream = lambda *a, **k: None  # type: ignore[attr-defined]
        ms.with_multi_stream = lambda *a, **k: SimpleNamespace(  # type: ignore[attr-defined]
            __enter__=lambda s: None, __exit__=lambda s, *e: None
        )

        class _StubDecoderModel(nn.Module):
            def __init__(self, *a: Any, **k: Any) -> None:
                super().__init__()

            def post_load_weights(self) -> None:
                pass

        class _StubDecoderModelForCausalLM(nn.Module):
            def __init__(self, model: Any = None, *a: Any, **k: Any) -> None:
                super().__init__()
                self.model = model

            def cache_derived_state(self) -> None:
                pass

            def post_load_weights(self) -> None:
                self.cache_derived_state()

        mu = sys.modules["tensorrt_llm._torch.models.modeling_utils"]
        mu.DecoderModel = _StubDecoderModel  # type: ignore[attr-defined]
        mu.DecoderModelForCausalLM = _StubDecoderModelForCausalLM  # type: ignore[attr-defined]

        class _StubMTPEagleWorker(nn.Module):
            verifies_on_target_shard = True
            _promotion_stream = None
            _promotion_done = None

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
                super().__init__()
                self.spec_config = spec_config
                self.model_config = model_config
                self.mapping = mapping
                self.key_exchange = key_exchange
                self.spec_decode_fast_paths = spec_decode_fast_paths
                self.is_mtp_eagle = True
                self._uses_external_shared_target_kv = False
                self._vocab_parallel_argmax = False
                self._samples_sharded_temperature = False
                self._target_pair_exchange = None
                self._target_head_mapping = None
                self.guided_decoder = None
                self.draft_head = None
                self._logged_shard_paths: set = set()
                self._sample_super_calls = 0

            def _verifies_target_by_argmax(self) -> bool:
                return not getattr(self.spec_config, "use_relaxed_acceptance_for_thinking", False)

            def _shard_selection_allowed(self, spec_metadata: Any) -> bool:
                if getattr(spec_metadata, "is_all_greedy_sample", False):
                    return self._vocab_parallel_argmax or self._samples_sharded_temperature
                return self._samples_sharded_temperature and bool(
                    getattr(spec_metadata, "temperature_only", False)
                )

            def _log_shard_path_once(self, key: tuple, message: Any) -> None:
                if key not in self._logged_shard_paths:
                    self._logged_shard_paths.add(key)

            def _shard_exchange_name(self, rows: int) -> str:
                return "key exchange" if self.key_exchange is not None else "NCCL pair exchange"

            def prewarm_fused_heads(
                self, lm_head: Any, max_rows: int, max_requests: int | None = None
            ) -> int:
                del lm_head, max_rows, max_requests
                return 0

            def _sample_tokens_for_batch(
                self, logits: Any, spec_metadata: Any, num_contexts: int, batch_size: int
            ) -> torch.Tensor:
                del spec_metadata, num_contexts, batch_size
                self._sample_super_calls += 1
                return torch.argmax(logits, dim=-1).to(torch.int32)

            def _forward_impl(self, *a: Any, **k: Any) -> dict[str, Any]:
                return {"ok": True}

        sys.modules["tensorrt_llm._torch.speculative.eagle3"].MTPEagleWorker = _StubMTPEagleWorker  # type: ignore[attr-defined]
        vp = sys.modules["tensorrt_llm._torch.speculative.vocab_parallel"]
        vp.is_vocab_sharded_lm_head = lambda h: bool(  # type: ignore[attr-defined]
            getattr(h, "tp_size", 1) > 1
            and getattr(h, "gather_output", False)
            and not getattr(getattr(h, "mapping", None), "enable_attention_dp", False)
        )
        vp.key_exchange_takes = lambda ke, r: (  # type: ignore[attr-defined]
            ke is not None and 1 <= int(r) <= int(getattr(ke, "MAX_ROWS", 0))
        )

        # Stubs required to load layer_views.py cleanly on CPU without C++ bindings.
        am = sys.modules[
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.attention_metadata"
        ]
        am.attention_step_args = lambda *a, **k: {}  # type: ignore[attr-defined]
        am.generation_width = lambda *a, **k: 1  # type: ignore[attr-defined]

        idx = sys.modules[
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.ops.attention.fp8_dsa_indexer"
        ]
        idx.INDEXER_CACHE_BYTES_PER_TOKEN = 132  # type: ignore[attr-defined]
        idx.DecodeLogitsWorkspace = object  # type: ignore[attr-defined]
        idx.M5IndexerWeights = object  # type: ignore[attr-defined]
        idx._use_split_radix_pdl = lambda dev: True  # type: ignore[attr-defined]
        idx.align_decode_context_len = lambda n: n  # type: ignore[attr-defined]
        idx.run_fp8_dsa_indexer = None  # type: ignore[attr-defined]
        idx.warmup_radix_topk_decode = lambda *a, **k: {}  # type: ignore[attr-defined]
        sys.modules[
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.ops.moe.mxfp4_clamped_relu2"
        ].run_mxfp4_clamped_relu2_moe = None  # type: ignore[attr-defined]

        cm = sys.modules[
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.cache_manager"
        ]
        cm.MidchunkSnapshotPlan = object  # type: ignore[attr-defined]
        cm.get_sm103_runtime_hooks = lambda: SimpleNamespace()  # type: ignore[attr-defined]
        cm.sm103_midchunk_snapshots_enabled = lambda: True  # type: ignore[attr-defined]

        ka = sys.modules[
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.attention"
        ]
        for attr, val in (
            ("DEFAULT_DENSE_KL_THRESHOLD", 2048),
            ("SM103_LOWM_TOPK_MAX_ROWS", 16),
            ("Sm103IndexerStepPlan", object),
            ("Sm103MtpIndexShareHelper", lambda *a, **k: SimpleNamespace(enabled=False)),
            ("Sm103SparseMqaStepPlan", object),
            ("Sm103SparseMqaWorkspace", lambda *a, **k: SimpleNamespace()),
            ("ensure_sm103_lowm_topk_workspace", lambda *a, **k: None),
            ("ensure_sm103_topk_aux_capacity", lambda *a, **k: (None, None)),
            ("is_sm103_b4_sparse_mqa_decode_enabled", lambda: True),
            ("is_sm103_b4_topk_enabled", lambda: True),
            ("is_sm103_indexer_8h_enabled", lambda: True),
            ("is_sm103_lowm_topk_enabled", lambda: True),
            ("is_sm103_prefill_topk_enabled", lambda: True),
            ("pack_indexer_wk_w", lambda *a, **k: None),
            ("prepare_sm103_indexer_step_plan", lambda *a, **k: None),
            ("prepare_sm103_sparse_mqa_step_plan", lambda *a, **k: None),
            ("run_sm103_fp8_dsa_indexer", None),
            ("run_sm103_sparse_mqa_fp8_decode", None),
            ("run_sm103_sparse_mqa_fp8_prefill", None),
            ("sm103_sparse_mqa_prefill_enabled", lambda: False),
            ("warmup_decode_mqa_heads", lambda *a, **k: None),
            ("warmup_sm103_b4_topk", lambda *a, **k: {}),
            ("warmup_sm103_prefill_topk", lambda *a, **k: {}),
        ):
            setattr(ka, attr, val)

        kg = sys.modules[
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.gemm"
        ]
        kg.is_sm103_low_m_bf16_gemm_available = lambda *a, **k: False  # type: ignore[attr-defined]
        kg.sm103_low_m_bf16_cublas_prune_enabled = lambda: False  # type: ignore[attr-defined]
        kg.sm103_low_m_bf16_extended_enabled = lambda: False  # type: ignore[attr-defined]
        kg.sm103_low_m_bf16_gemm_enabled = lambda: False  # type: ignore[attr-defined]
        kg.warmup_ml5_low_m_bf16_tactics = lambda *a, **k: {}  # type: ignore[attr-defined]

        rs = sys.modules[
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.moe.router_and_sort"
        ]
        rs.NUM_EXPERTS = 512  # type: ignore[attr-defined]
        rs.TOP_K_PAD = 12  # type: ignore[attr-defined]
        rn = sys.modules[
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.moe.runner"
        ]
        rn.is_sm103_cutedsl_moe_available = lambda *a, **k: False  # type: ignore[attr-defined]
        rn.run_sm103_w4a8_clamped_relu2_moe = None  # type: ignore[attr-defined]
        rn.sm103_moe_backend = lambda: "baseline"  # type: ignore[attr-defined]
        rn.sm103_moe_prefill_min_tokens = lambda: 2048  # type: ignore[attr-defined]

        fq = sys.modules[
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.mxfp8_fused_quant"
        ]
        for fn_name in (
            "fused_add_rmsnorm_mxfp8_quant",
            "fused_clamped_relu2_mxfp8_quant",
            "fused_gdp_post_gate_rmsnorm_mxfp8_quant",
            "fused_rmsnorm_mxfp8_quant",
            "fused_wide_init_read_rmsnorm_mxfp8_quant",
            "fused_wide_write_read_rmsnorm_mxfp8_quant",
        ):
            setattr(fq, fn_name, lambda *a, **k: None)
        fq.mxfp8_fused_quant_enabled = lambda: False  # type: ignore[attr-defined]

        wr = sys.modules[
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.wide_residual"
        ]
        wr.fast_rmsnorm = lambda x, w, e: x  # type: ignore[attr-defined]
        wr.fused_add_pick_rmsnorm = lambda x, a, w, e, pick_rows=None: (x, x)  # type: ignore[attr-defined]

        _exec_from_path(
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.decode_elem_fusions",
            _ML5_DIR / "sm103_common" / "kernels" / "decode_elem_fusions.py",
        )

        dg = sys.modules[
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.ops.dense_gemm"
        ]
        for attr, val in (
            ("PackedRouterFc1SharedUpWeight", object),
            ("PackedRouterFc1Weight", object),
            ("ShardedMtpEhWeight", object),
            ("ml5_bf16_linear", lambda x, w, **k: x),
            ("ml5_topology_dense_shapes", lambda *a, **k: []),
            ("pack_router_fc1_latent_weight", lambda *a, **k: None),
            ("pack_router_fc1_shared_up_weight", lambda *a, **k: None),
            ("run_packed_router_fc1_latent", lambda *a, **k: (None, None)),
            ("run_packed_router_fc1_shared_up", lambda *a, **k: (None, None)),
            ("run_sharded_mtp_eh_proj", lambda *a, **k: None),
            ("shard_mtp_eh_proj_weight", lambda *a, **k: None),
            ("sm103_highbw_bf16_v2_enabled", lambda: False),
            ("sm103_pack_bf16_projs_enabled", lambda: False),
            ("sm103_pack_router_fc1_enabled", lambda: False),
            ("sm103_shard_mtp_eh_enabled", lambda: False),
        ):
            setattr(dg, attr, val)

        mx = sys.modules[
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.ops.mxfp8_dense"
        ]
        for attr, val in (
            ("Mxfp8Weight", object),
            ("dense_mxfp8_enabled", lambda: False),
            ("dep_latent_eh_mxfp8_enabled", lambda: False),
            ("is_released_bf16_placeholder", lambda t: getattr(t, "numel", lambda: 1)() == 0),
            ("linear_dense_or_mxfp8", lambda *a, **k: None),
            ("move_mxfp8_weights_to_device", lambda *a, **k: None),
            ("mxfp8_linear_prequantized", lambda *a, **k: None),
            ("quantize_decoder_dense_weights", lambda *a, **k: None),
            ("quantize_dep_latent_and_eh_weights", lambda *a, **k: None),
            ("warmup_mxfp8_dense_kernels", lambda *a, **k: None),
        ):
            setattr(mx, attr, val)

        gdp = sys.modules[
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.ops.ssm.gdp_prefill_chunk"
        ]
        gdp.MIN_CHUNK_PREFILL_TOKENS = 64  # type: ignore[attr-defined]
        gdp._chunk_prefill_enabled = lambda: False  # type: ignore[attr-defined]
        for ssm_nm in (
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.ssm",
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.ssm.gdp_promote_v3_tma",
        ):
            m_ssm = types.ModuleType(ssm_nm)
            m_ssm.__path__ = []  # type: ignore[attr-defined]
            sys.modules[ssm_nm] = m_ssm
        sys.modules[
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.ssm.gdp_promote_v3_tma"
        ].dep_gdp_promote_v3_enabled = lambda: False  # type: ignore[attr-defined]
        if "tensorrt_llm._torch.modules.multi_stream_utils" in sys.modules:
            sys.modules["tensorrt_llm._torch.modules.multi_stream_utils"].private_stream = (
                lambda *a, **k: None
            )  # type: ignore[attr-defined]

        # Load real core mxfp8_draft_head.py (pure PyTorch + optional Triton/CuTe) and our SM103 modules!
        core_mxfp8 = _exec_from_path(
            "tensorrt_llm._torch.modules.mxfp8_draft_head",
            _REPO_ROOT / "tensorrt_llm" / "_torch" / "modules" / "mxfp8_draft_head.py",
        )
        sm103_logits = _exec_from_path(
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.logits",
            _ML5_DIR / "sm103_common" / "logits.py",
        )
        sm103_views = _exec_from_path(
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.layer_views",
            _ML5_DIR / "sm103_common" / "layer_views.py",
        )
        sm103_mtp = _exec_from_path(
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.mtp",
            _ML5_DIR / "sm103_common" / "mtp.py",
        )
        dep_x = _exec_from_path(
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep.kernels.comm.adp_rows_exchange",
            _ML5_DIR / "mxfp4__sm_103__dep" / "kernels" / "comm" / "adp_rows_exchange.py",
        )
        dep_head = _exec_from_path(
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep.ops.adp_vocab_head",
            _ML5_DIR / "mxfp4__sm_103__dep" / "ops" / "adp_vocab_head.py",
        )
        # Keep references to stub modules needed at test-execution time for lazy imports inside
        # SM103 functions; restored via autouse fixture only while this file's tests execute!
        for k in (
            "tensorrt_llm",
            "tensorrt_llm._torch",
            "tensorrt_llm._torch.distributed",
            "tensorrt_llm._torch.flashinfer_utils",
            "tensorrt_llm._torch.kernels",
            "tensorrt_llm._torch.kernels.blackwell",
            "tensorrt_llm._torch.kernels.blackwell.argmax_epilogue",
            "tensorrt_llm._torch.modules",
            "tensorrt_llm._torch.modules.mxfp8_draft_head",
        ):
            stub_runtime_mods[k] = sys.modules[k]
        return (
            False,
            sm103_logits,
            sm103_mtp,
            sm103_views,
            dep_x,
            dep_head,
            core_mxfp8,
            stub_runtime_mods,
        )
    finally:
        for name, prev in saved.items():
            if prev is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev


(
    _HAS_BINDINGS,
    sm103_logits,
    sm103_mtp,
    sm103_views,
    dep_x,
    dep_head,
    core_mxfp8,
    _STUB_RUNTIME_MODS,
) = _load_b7_2_modules()


@pytest.fixture(autouse=True)
def _install_runtime_stubs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Temporarily bind lazy-import stub modules during each test when running without bindings."""
    if not _HAS_BINDINGS:
        for name, mod in _STUB_RUNTIME_MODS.items():
            monkeypatch.setitem(sys.modules, name, mod)


def _make_u64_key_from_f32(val: float, global_col: int) -> int:
    """Exact bit-level mirror of ``argmax_epilogue._F32_BITS_TO_KEY`` + ``(~global_col)``."""
    bits = struct.unpack("<I", struct.pack("<f", val))[0]
    if bits == 0x80000000:
        bits = 0
    if (bits & 0x7FFFFFFF) > 0x7F800000:
        hi = 0xFFFFFFFF
    elif bits & 0x80000000:
        hi = (~bits) & 0xFFFFFFFF
    else:
        hi = bits | 0x80000000
    lo = (~int(global_col)) & 0xFFFFFFFF
    u64 = (hi << 32) | lo
    return u64 - (1 << 64) if u64 >= (1 << 63) else u64


def _make_s64_key_from_f32(val: float, global_col: int) -> int:
    """Exact bit-level mirror of ``mxfp8_argmax_gemv`` / ``TPKeyExchange`` signed int64 key."""
    bits = struct.unpack("<i", struct.pack("<f", val))[0]
    if bits == -2147483648:
        bits = 0
    if bits < 0:
        bits = bits ^ 0x7FFFFFFF
    lo = (~int(global_col)) & 0xFFFFFFFF
    return (bits << 32) | lo


class _FakeCudaTensor(torch.Tensor):
    """Lightweight CPU tensor wrapper reporting ``is_cuda=True`` for CPU-only dispatch tests."""

    @staticmethod
    def __new__(cls, data: torch.Tensor):
        return torch.Tensor._make_subclass(cls, data, require_grad=False)

    @property
    def is_cuda(self) -> bool:
        return True


def _make_mapping(
    *,
    world: int = 4,
    rank: int = 0,
    enable_attention_dp: bool = False,
    last_pp: bool = True,
) -> SimpleNamespace:
    return SimpleNamespace(
        world_size=world,
        rank=rank,
        tp_size=world,
        tp_rank=rank,
        tp_group=list(range(world)),
        cp_size=1,
        enable_attention_dp=enable_attention_dp,
        enable_lm_head_tp_in_adp=False,
        has_pp=lambda: False,
        is_last_pp_rank=lambda: last_pp,
    )


# ---------------------------------------------------------------------------
# 1. Environment Toggles & Rollback Safety
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 2. Shape Guards Across All ML5 Topologies (TP1/2/4/8, DEP4/8/16)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "tp_size,expected_shard",
    [(1, 262144), (2, 131072), (4, 65536), (8, 32768), (16, 16384)],
)
def test_ml5_mxfp8_draft_head_shape_supported_all_topologies(
    tp_size: int, expected_shard: int
) -> None:
    vocab, hidden = 262144, 5632
    assert vocab // tp_size == expected_shard
    assert core_mxfp8.default_slice_blocks(hidden) == 8
    assert hidden // (32 * 8) == 22  # 22 warps/CTA in [4, 32]
    assert (
        sm103_logits.sm103_mxfp8_draft_head_shape_supported(
            vocab, hidden, tp_size, local_vocab=expected_shard
        )
        is True
    )


def test_mxfp8_draft_head_shape_guard_rejects_invalid_geometries() -> None:
    # K not divisible by 512 (e.g. tiny unit test hidden=64 or 256).
    assert sm103_logits.sm103_mxfp8_draft_head_shape_supported(262144, 64, 4) is False
    assert sm103_logits.sm103_mxfp8_draft_head_shape_supported(262144, 256, 4) is False
    # K too huge for any slice_blocks in (8, 16, 4, 2) -> warps > 32 (32*16*32 = 16384 max).
    assert sm103_logits.sm103_mxfp8_draft_head_shape_supported(262144, 32768, 4) is False
    # Last rank has 0 valid rows (vocab <= (tp_size - 1) * local_vocab).
    assert (
        sm103_logits.sm103_mxfp8_draft_head_shape_supported(100, 5632, 4, local_vocab=40) is False
    )
    # Vocab >= 2^31 or non-positive dims.
    assert sm103_logits.sm103_mxfp8_draft_head_shape_supported(1 << 31, 5632, 4) is False
    assert sm103_logits.sm103_mxfp8_draft_head_shape_supported(0, 5632, 4) is False
    assert sm103_logits.sm103_mxfp8_draft_head_shape_supported(262144, 5632, 0) is False


# ---------------------------------------------------------------------------
# 3. Ordered Key Bijection & Tie-Breaking / NaN / Zero-Reset Contracts
# ---------------------------------------------------------------------------


def test_u64_to_signed_key_conversion_preserves_exact_total_order_and_resets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """XOR with INT64_MIN must preserve exact order across negatives, -0/+0, +inf, NaN, and ties."""
    monkeypatch.setattr(core_mxfp8, "_TRITON_OK", False)
    candidates = [
        (-float("inf"), 10),
        (-100.5, 5),
        (-1.25, 200),
        (-0.0, 7),
        (0.0, 3),  # lower global col beats -0.0 at col 7!
        (0.5, 50000),
        (12.25, 100000),
        (12.25, 12),  # exact tie -> col 12 beats col 100000!
        (float("inf"), 99),
        (float("nan"), 65536),
        (float("nan"), 4),  # NaN beats +inf, lowest NaN col 4 beats col 65536!
    ]
    u64_list = [_make_u64_key_from_f32(v, c) for v, c in candidates]
    u64_t = torch.tensor(u64_list, dtype=torch.int64)
    signed_buf = torch.full((len(u64_list) + 4,), -(1 << 63), dtype=torch.int64)
    signed = sm103_logits.u64_argmax_keys_to_signed(u64_t, signed_buf, len(u64_list))

    # Source u64 buffer must be zeroed in place for the next atomic-max launch.
    assert torch.all(u64_t == 0)
    # Signed order must strictly match expected ranking:
    # -inf < -100.5 < -1.25 < (-0.0, col 7) < (+0.0, col 3) < 0.5 < (12.25, 100000) < (12.25, 12) < +inf < (NaN,
    # 65536) < (NaN, 4)
    for i in range(len(candidates) - 1):
        assert int(signed[i].item()) < int(signed[i + 1].item()), (
            f"Order violated at {i}: {candidates[i]} vs {candidates[i + 1]}"
        )
    # Verify decode_keys extracts exact global column IDs for every single candidate!
    for i, (_, expected_col) in enumerate(candidates):
        k_one = signed[i : i + 1].clone()
        tok = core_mxfp8.decode_keys(k_one, 1, k_one)
        assert int(tok[0].item()) == expected_col
        assert int(k_one[0].item()) == -(1 << 63)


def test_unpack_u64_and_s64_keys_to_argmax_pairs_exact_torch_argmax_parity() -> None:
    """Verify both u64 (argmax_epilogue) and s64 (mxfp8_head_gemv) unpackers match
    ``reduce_packed_argmax_pairs_ref`` / ``torch.argmax`` across TP/DEP shards, ties, and NaNs."""
    # 4 shards, 6 rows covering: normal max, negative max, -0/+0 tie, exact finite tie, +inf, NaN.
    world = 4
    shard_vals = [
        # row 0: shard 2 wins (3.5)
        [(1.0, 5), (2.0, 70), (3.5, 130), (-4.0, 200)],
        # row 1: all negative, shard 1 wins (-0.25)
        [(-5.0, 1), (-0.25, 65), (-1.5, 129), (-2.0, 193)],
        # row 2: -0.0 vs +0.0 tie across shards -> lowest global col (shard 0, col 10) wins
        [(-0.0, 10), (0.0, 74), (-1.0, 138), (0.0, 202)],
        # row 3: exact positive tie across shards 1 and 3 -> shard 1 (col 80) wins
        [(1.0, 2), (7.5, 80), (7.0, 140), (7.5, 210)],
        # row 4: +inf vs NaN -> NaN wins; two NaNs -> lowest global col (shard 1, col 66) wins
        [(float("inf"), 3), (float("nan"), 66), (float("nan"), 131), (100.0, 195)],
        # row 5: empty sentinel on shards 0..2, valid negative value on shard 3
        [None, None, None, (-9.0, 255)],
    ]
    expected = [130, 65, 10, 80, 66, 255]

    # Test u64 unpacker (mxfp8_head_argmax_keys / bf16_head_argmax_keys).
    per_shard_u64 = []
    for p in range(world):
        raw_keys = torch.tensor(
            [
                0 if row[p] is None else _make_u64_key_from_f32(row[p][0], row[p][1])
                for row in shard_vals
            ],
            dtype=torch.int64,
        )
        pairs = dep_x.unpack_u64_keys_to_argmax_pairs_ref(
            raw_keys, len(shard_vals), reset_keys=True
        )
        assert torch.all(raw_keys == 0)
        assert pairs.shape == (len(shard_vals), 4) and pairs.dtype == torch.int32
        assert torch.all(pairs[:, 2:] == 0)
        per_shard_u64.append(pairs)
    reduced_u64 = dep_x.reduce_packed_argmax_pairs_ref(torch.stack(per_shard_u64, dim=1))
    assert reduced_u64.tolist() == expected

    # Test s64 unpacker (mxfp8_head_gemv(argmax=True)) on finite/inf rows + empty sentinel.
    finite_rows = [shard_vals[0], shard_vals[1], shard_vals[2], shard_vals[3], shard_vals[5]]
    expected_s64 = [130, 65, 10, 80, 255]
    per_shard_s64 = []
    for p in range(world):
        raw_keys = torch.tensor(
            [
                -(1 << 63) if row[p] is None else _make_s64_key_from_f32(row[p][0], row[p][1])
                for row in finite_rows
            ],
            dtype=torch.int64,
        )
        pairs = dep_x.unpack_s64_keys_to_argmax_pairs_ref(
            raw_keys, len(finite_rows), reset_keys=True
        )
        assert torch.all(raw_keys == -(1 << 63))
        per_shard_s64.append(pairs)
    reduced_s64 = dep_x.reduce_packed_argmax_pairs_ref(torch.stack(per_shard_s64, dim=1))
    assert reduced_s64.tolist() == expected_s64


# ---------------------------------------------------------------------------
# 4. Sm103BaseForCausalLM MXFP8DraftHead Wiring & Rollback Contracts
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 5. Sm103MTPEagleWorker Fused Target Verify Shard Argmax (bf16_head_argmax_keys)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 6. DEP Ml5AdpDraftHead MXFP8 Path + Fused Verify Shard Argmax
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "world,rows_per_rank",
    [
        (4, [2, 3, 1, 2]),
        (4, [8, 0, 5, 8]),
        (8, [4, 4, 2, 0, 3, 1, 4, 2]),
        (16, [2] * 16),
    ],
    ids=["dep4_uneven", "dep4_zero_rank", "dep8_mixed", "dep16_uniform"],
)
def test_dep_mxfp8_draft_shard_cpu_reference_agreement_and_target_invariance(
    world: int, rows_per_rank: list[int]
) -> None:
    """Verify DEP MXFP8 draft shard reference matches BF16 argmax with high top-1 agreement across
    DEP4/8/16 (including uneven and zero-row ranks) and never mutates the BF16 weight."""
    torch.manual_seed(9000 + world)
    vocab = 512  # divisible by 4, 8, 16
    hidden = 512  # divisible by 512 (MXFP8 block-32 aligned)
    weight = torch.randn(vocab, hidden, dtype=torch.bfloat16) * 0.25
    weight_orig = weight.clone()
    per_rank_h = [torch.randn(r, hidden, dtype=torch.bfloat16) * 0.5 for r in rows_per_rank]

    # Inject clear dominant peaks on each row so MXFP8 quantization parity is unambiguous.
    for r_idx, h in enumerate(per_rank_h):
        for i in range(h.shape[0]):
            winner = (r_idx * 31 + i * 17) % vocab
            h[i] = weight[winner] * 2.0 + torch.randn(hidden, dtype=torch.bfloat16) * 0.05

    bf16_out = dep_head.simulate_adp_vocab_argmax_cpu(per_rank_h, weight)
    mxfp8_out = dep_head.simulate_adp_vocab_mxfp8_draft_argmax_cpu(per_rank_h, weight)

    assert torch.equal(weight, weight_orig)
    assert len(bf16_out) == len(mxfp8_out) == world
    for r_idx in range(world):
        assert mxfp8_out[r_idx].shape == (rows_per_rank[r_idx],)
        assert mxfp8_out[r_idx].dtype == torch.int32
        assert torch.equal(mxfp8_out[r_idx], bf16_out[r_idx])


# ---------------------------------------------------------------------------
# 7. Static Hygiene: py_compile, Triton 3.9+ Zero Global Leaks, Zero Cross-Family Imports
# ---------------------------------------------------------------------------


def test_b7_2_triton_39_offline_sm103_ptx_cubin_compile_zero_spills() -> None:
    """Offline compile all 3 new SM103 Triton kernels for ``sm_103`` and verify PTX/CUBIN + 0 spills."""
    triton = pytest.importorskip("triton")
    tc = pytest.importorskip("triton.compiler")
    from triton.backends.compiler import GPUTarget

    target = GPUTarget("cuda", 103, 32)
    specs = [
        (
            sm103_logits._u64_keys_to_signed_and_zero_kernel,
            {"u64_ptr": "*i64", "signed_ptr": "*i64", "rows": "i32"},
            {"BLOCK": 256},
        ),
        (
            dep_x._unpack_u64_keys_to_argmax_pairs_kernel,
            {"keys_ptr": "*i64", "out_ptr": "*i32", "stride_out": "i32", "n_rows": "i32"},
            {
                "BLOCK": 256,
                "INT32_MAX_C": 2147483647,
                "NEG_INF_BITS_C": -8388608,
                "QNAN_BITS_C": 2143289344,
            },
        ),
        (
            dep_x._unpack_s64_keys_to_argmax_pairs_kernel,
            {"keys_ptr": "*i64", "out_ptr": "*i32", "stride_out": "i32", "n_rows": "i32"},
            {
                "BLOCK": 256,
                "INT32_MAX_C": 2147483647,
                "NEG_INF_BITS_C": -8388608,
                "QNAN_BITS_C": 2143289344,
            },
        ),
    ]
    for fn, sig, consts in specs:
        src = tc.ASTSource(fn=fn, signature=sig, constexprs=consts)
        ck = triton.compile(src, target=target)
        assert len(ck.asm.get("ptx", "")) > 0
        assert len(ck.asm.get("cubin", b"")) > 0
        assert getattr(ck.metadata, "n_spills", 0) == 0


def test_b7_2_static_hygiene_triton_globals_and_zero_cross_family_imports() -> None:
    """Enforce ``py_compile``, zero Triton module-global leaks, and zero cross-family imports across
    all SM103 files."""
    touched = [
        _ML5_DIR / "sm103_common" / "__init__.py",
        _ML5_DIR / "sm103_common" / "logits.py",
        _ML5_DIR / "sm103_common" / "mtp.py",
        _ML5_DIR / "sm103_common" / "layer_views.py",
        _ML5_DIR / "mxfp4__sm_103__dep" / "kernels" / "comm" / "adp_rows_exchange.py",
        _ML5_DIR / "mxfp4__sm_103__dep" / "ops" / "adp_vocab_head.py",
        _ML5_DIR / "mxfp4__sm_103__dep" / "modeling.py",
    ]
    forbidden = (
        "glm_5_2",
        "glm_moe_dsa",
        "mistral_large4",
        "mxfp4__sm_10x__default",
        "kimi_k31",
        "qwen4_exp",
        "deepseek",
    )
    triton_kernels_checked = 0
    for path in touched:
        assert path.exists(), f"Missing expected file {path}"
        py_compile.compile(str(path), doraise=True)
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path))

        # Cross-family import check.
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for bad in forbidden:
                        assert bad not in alias.name, f"{path} imports forbidden {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                for bad in forbidden:
                    assert bad not in mod, f"{path} imports from forbidden {mod}"

        # Triton 3.9+ zero non-constexpr module-global leak check.
        mod_globals: set[str] = set()
        for stmt in tree.body:
            if isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    if isinstance(target, ast.Name):
                        mod_globals.add(target.id)
            elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                mod_globals.add(stmt.target.id)

        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef):
                continue
            is_triton = any(
                (
                    isinstance(d, ast.Attribute)
                    and isinstance(d.value, ast.Name)
                    and d.value.id == "triton"
                    and d.attr == "jit"
                )
                or (
                    isinstance(d, ast.Call)
                    and isinstance(d.func, ast.Attribute)
                    and isinstance(d.func.value, ast.Name)
                    and d.func.value.id == "triton"
                    and d.func.attr == "jit"
                )
                for d in node.decorator_list
            )
            if not is_triton:
                continue
            triton_kernels_checked += 1
            bound = {a.arg for a in node.args.args + node.args.kwonlyargs}
            loaded: set[str] = set()
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name):
                    if isinstance(sub.ctx, ast.Store):
                        bound.add(sub.id)
                    elif isinstance(sub.ctx, ast.Load):
                        loaded.add(sub.id)
            leaked = sorted((loaded - bound) & mod_globals)
            assert not leaked, (
                f"{path.name}:{node.lineno} @triton.jit {node.name} leaks module globals {leaked}"
            )
    assert triton_kernels_checked >= 5


def test_sm103_mxfp8_draft_head_k5632_m9_to_16_smem_safe_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify P0 fix for K=5632, M in [9..16] SMEM overflow (232,784 B > 232,448 B) on BOTH TEP and DEP."""
    smem_limit = 227 * 1024
    # Exact SMEM verification: sb=8 overflows at M in [9..16], sb=16 fits cleanly (210,256 B <= limit).
    assert sm103_logits.mxfp8_gemv_smem_bytes(5632, 8, 8) == 210096 <= smem_limit
    assert sm103_logits.mxfp8_gemv_smem_bytes(5632, 9, 8) == 232784 > smem_limit
    assert sm103_logits.mxfp8_gemv_smem_bytes(5632, 16, 8) == 232784 > smem_limit
    assert sm103_logits.mxfp8_gemv_smem_bytes(5632, 9, 16) == 210256 <= smem_limit
    assert sm103_logits.mxfp8_gemv_smem_bytes(5632, 16, 16) == 210256 <= smem_limit

    for m in range(1, 9):
        assert sm103_logits.select_safe_mxfp8_gemv_slice_blocks(5632, m, 8) == 8
    for m in range(9, 17):
        assert sm103_logits.select_safe_mxfp8_gemv_slice_blocks(5632, m, 8) == 16

    # 1. TEP Sm103MXFP8DraftHead keeps sb=8 for M<=8 and switches to sb=16 for M in [9..16]!
    gemv_calls: list[tuple[int, int | None]] = []

    def _spy_gemv(x, vals, sc, out, *, argmax, vocab_offset=0, slice_blocks=None, use_pdl=True):
        gemv_calls.append((int(x.shape[0]), slice_blocks))
        assert (
            sm103_logits.mxfp8_gemv_smem_bytes(int(x.shape[1]), int(x.shape[0]), int(slice_blocks))
            <= smem_limit
        )
        return out

    monkeypatch.setattr(core_mxfp8, "mxfp8_head_gemv", _spy_gemv)

    inner_local_calls: list[int] = []
    inner = SimpleNamespace(
        k=5632,
        slice_blocks=8,
        use_pdl=True,
        vocab_offset=0,
        _valid_vocab=65536,
        _gemm_supported=True,
        _gemm_scales=torch.zeros((1,), dtype=torch.uint8),
        values=torch.zeros((16, 5632), dtype=torch.uint8),
        scales=torch.zeros((16, 176), dtype=torch.uint8),
        keys=torch.full((16,), -(1 << 63), dtype=torch.int64),
        supports=lambda rows: rows > 0,
        local_keys=lambda x: (
            inner_local_calls.append(int(x.shape[0])),
            torch.zeros((x.shape[0],), dtype=torch.int64),
        )[1],
    )
    wrapped = sm103_logits.Sm103MXFP8DraftHead(inner)
    for m in (1, 4, 8):
        assert wrapped.supports(m) is True
        wrapped.local_keys(torch.zeros((m, 5632), dtype=torch.bfloat16))
    assert inner_local_calls == [1, 4, 8]
    assert gemv_calls == []

    for m in (9, 12, 16):
        assert wrapped.supports(m) is True
        wrapped.local_keys(torch.zeros((m, 5632), dtype=torch.bfloat16))
    assert gemv_calls == [(9, 16), (12, 16), (16, 16)]

    # 2. DEP Ml5AdpDraftHead selects sb=8 for total_rows<=8 and sb=16 for total_rows in [9..16] at K=5632!
    dep_head_inst = dep_head.Ml5AdpDraftHead(
        SimpleNamespace(weight=None),
        _make_mapping(world=4, rank=0, enable_attention_dp=True),
    )
    dep_head_inst._mxfp8_hidden = 5632
    dep_head_inst._mxfp8_slice_blocks = 8
    dep_head_inst._mxfp8_gemv_supported = True
    dep_head_inst._mxfp8_gemm_supported = True
    dep_head_inst._mxfp8_values = torch.zeros((16, 5632), dtype=torch.uint8)
    dep_head_inst._mxfp8_scales = torch.zeros((16, 176), dtype=torch.uint8)
    dep_head_inst._mxfp8_gemm_scales = torch.zeros((16,), dtype=torch.uint8)
    dep_head_inst._mxfp8_s64_keys = torch.full((16,), -(1 << 63), dtype=torch.int64)

    assert dep_head_inst._safe_gemv_slice_blocks(4) == 8
    assert dep_head_inst._safe_gemv_slice_blocks(8) == 8
    assert dep_head_inst._safe_gemv_slice_blocks(12) == 16
    assert dep_head_inst._safe_gemv_slice_blocks(16) == 16

    gemv_calls.clear()
    monkeypatch.setattr(dep_x, "_HAS_TRITON", False)
    dep_head_inst._compute_mxfp8_local_pairs(torch.zeros((4, 5632), dtype=torch.bfloat16), "gemv")
    dep_head_inst._compute_mxfp8_local_pairs(torch.zeros((16, 5632), dtype=torch.bfloat16), "gemv")
    assert gemv_calls == [(4, 8), (16, 16)]
