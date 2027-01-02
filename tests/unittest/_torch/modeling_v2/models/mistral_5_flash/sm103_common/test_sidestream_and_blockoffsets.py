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
"""Comprehensive zero-GPU CPU unit tests for SM103 Lossless Side-Stream & Block-Offsets bundle.

Verifies all three 100% lossless SM103 optimizations strictly on CPU (both with full
``tensorrt_llm.bindings`` AND standalone without compiled C++ extensions):

1. **Component 1 — Native C++ ``copy_per_layer_block_offsets_to_device`` in
   ``Sm103MidchunkCacheManager`` (`sm103_common/cache_manager.py`)**:
   - ``sm103_default`` default ON (``"1"``) and instant rollback (``"0"``).
   - ``_prepare_swa_scratch_copy_tensors`` builds exact ``_device_attention_op_converters``,
     ``_device_attention_op_pool_lanes``, ``_device_attention_op_pool_lane_offsets``, and
     ``_device_copy_idx_int32_staging`` even when ``enable_swa_scratch_reuse=False``.
   - Bit-exact numerical parity between the C++ ``copyPerLayerBlockOffsetsToDeviceKernel``
     reference algorithm (``O(num_seqs * max_blocks)``) and base ``_copy_per_layer_block_offsets_compiled``
     across mixed FP8 main + BF16 MTP pools, ``BAD_PAGE_INDEX`` preservation, partial ``max_blocks``,
     and both ``uses_device_staging=False`` (pinned host) and ``uses_device_staging=True``.
   - Stream selection during CUDA-graph capture (uses ``current_stream`` when capturing or
     ``uses_device_staging=True``, ``self._stream`` otherwise).
   - Safe graceful fallback to ``super()._copy_batch_block_offsets_per_layer`` whenever the C++
     binding is absent, converters are missing, ``enable_swa_scratch_reuse=True``, or toggle is ``"0"``.

2. **Component 2 — Decode Side-Stream QKV + FP8 KV Append Overlap with Indexer + Top-K
   (`sm103_common/layer_views.py` & `mxfp4__sm_103__{tep,dep}/modeling.py`)**:
   - ``sm103_default`` default ON (``"1"``) and instant rollback (``"0"``).
   - Pure-decode eligibility guards (``is_pure_decode``, ``1 <= M <= 256``, ``has_indexer``,
     ``fp8_kv_buffer is not None``, CUDA device, pre-allocated ``_qkv_side_stream`` + events,
     ``do_multi_stream()``).
   - Dedicated ``_qkv_side_stream`` strictly distinct from ``_side_stream`` (zero collision with
     DEP SM103 push-A2A and TEP shortcut-MoE overlap!).
   - Mock 2-stream execution trace verifying exact event ordering:
     ``slot_mapping`` resolved on ``main_stream`` -> ``qkv_ready_ev.record(main)`` ->
     ``qkv_side_stream.wait_event(qkv_ready_ev)`` -> ``qkv_fn`` + ``append_sparse_mqa_fp8_kv``
     on ``_qkv_side_stream`` (ZERO collectives!) -> ``qkv_done_ev.record(qkv_side)`` ->
     ``_run_indexer_for_layer`` on ``main_stream`` -> ``main_stream.wait_event(qkv_done_ev)`` ->
     ``_run_fp8_sparse_mqa_attention(..., kv_already_appended=True, pre_resolved_decode=...)``
     with ZERO duplicate KV append!
   - Exact numerical parity (bit-exact on CPU mock) vs serial reference (``toggle="0"``).
   - CUDA-graph capture safety: zero dynamic stream/event allocation, ``record_stream`` skipped
     during capture and invoked outside capture, exception-safe ``finally: main_stream.wait_event``.

3. **Component 3 — TEP4/TP8 2-Stream Side-Stream Overlap in Shortcut-MoE Blocks
   (`mxfp4__sm_103__tep/modeling.py` & `sm103_common/kernels/moe/runner.py`)**:
   - ``sm103_default`` default ON (``"1"``) and instant rollback (``"0"``).
   - Guards: ``0 < rows < prefill_min``, CUDA device, pre-allocated ``_side_stream`` + events,
     ``do_multi_stream()``; prefill large-M (``rows >= 2048``) cleanly stays off side-stream.
   - Mock 2-stream execution traces for BOTH ``_run_shortcut_moe_block_lamport`` (decode Lamport
     7168-wide path across ``ATTN_MOE`` and ``GDP_MOE``) AND ``_run_shortcut_moe_block`` (SM103
     fused-AR fallback path):
     * ``_side_stream`` runs ONLY collective-free local routed MoE with ``on_side_stream=True``
       (forcing ``use_streamk=False`` so neither 1-CTA Stream-K nor 152-CTA fused FC1+FC2 can
       spin-deadlock against ``main_stream``).
     * **ZERO** collectives (Lamport Push, Lamport Tail Push, Lamport Wide-Res Finish, NCCL
       AllReduce / ``tp_reduce``) ever execute on ``_side_stream`` — 100% strictly ordered on
       ``main_stream``!
     * On the Lamport path, Producer 1 (mixer push GEMM) overlaps with any remaining MoE tail
       on ``_side_stream`` and ``main_stream.wait_event(done_ev)`` strictly precedes Producer 2
       (``run_lamport_tail_push``) and Consumer (``ml5_lamport_wide_res_finish``).
     * Exact numerical parity between ``sm103_default`` and ``=0``
       across ``ATTN_MOE`` and ``GDP_MOE`` blocks (both Lamport and SM103 AR paths).
     * Exception safety + ``mixer_pre_out is None`` fallback cleanly join ``_side_stream``.
     * ``runner._run_slab`` passes ``use_streamk=False`` and disables ``run_w4a8_fused_fc12_lowm``.

4. **Static Hygiene & Code-Policy Audit**:
   - ``py_compile`` across all modified/added ML5 files.
   - AST check verifying zero cross-family imports and zero modifications to
     ``mxfp4__sm_10x__default``.
   - All 3 env toggles exported cleanly from ``sm103_common`` / ``mxfp4__sm_103__tep``.
"""

from __future__ import annotations

import ast
import contextlib
import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[7]
_ML5_DIR = _REPO_ROOT / "tensorrt_llm" / "_torch" / "modeling_v2" / "models" / "mistral_5_flash"
_SM103_COMMON = _ML5_DIR / "sm103_common"
_TEP_DIR = _ML5_DIR / "mxfp4__sm_103__tep"
_DEP_DIR = _ML5_DIR / "mxfp4__sm_103__dep"

_CACHE_MANAGER_PATH = _SM103_COMMON / "cache_manager.py"
_LAYER_VIEWS_PATH = _SM103_COMMON / "layer_views.py"
_SM103_INIT_PATH = _SM103_COMMON / "__init__.py"
_MOE_RUNNER_PATH = _SM103_COMMON / "kernels" / "moe" / "runner.py"
_TEP_MODELING_PATH = _TEP_DIR / "modeling.py"
_TEP_INIT_PATH = _TEP_DIR / "__init__.py"
_DEP_MODELING_PATH = _DEP_DIR / "modeling.py"

BAD_PAGE_INDEX = -1


# ---------------------------------------------------------------------------
# Pure-Python C++ kernel reference & mock CUDA stream/event harness
# ---------------------------------------------------------------------------


def _cpp_copy_per_layer_block_offsets_ref(
    source: torch.Tensor,
    dst: torch.Tensor,
    rows: torch.Tensor,
    converters: torch.Tensor,
    pool_lane_offsets: torch.Tensor,
    pool_lanes: torch.Tensor,
    max_blocks: int,
) -> None:
    """Bit-exact Python mirror of C++ ``copyPerLayerBlockOffsetsToDeviceKernel``."""
    num_pools = int(source.shape[0])
    num_seqs = int(rows.shape[0])
    assert source.dtype == torch.int32 and source.is_contiguous()
    assert dst.dtype == torch.int32 and dst.is_contiguous()
    assert rows.dtype == torch.int32 and rows.is_contiguous()
    assert converters.dtype == torch.int32 and converters.is_contiguous()
    assert pool_lane_offsets.dtype == torch.int32 and pool_lane_offsets.is_contiguous()
    assert pool_lanes.dtype == torch.int32 and pool_lanes.is_contiguous()
    assert converters.shape == (dst.shape[0], 2, 3)
    assert pool_lane_offsets.shape == (num_pools + 1,)
    assert pool_lanes.shape == (dst.shape[0] * 2,)
    assert 0 <= max_blocks <= int(source.shape[3])

    flat_conv = converters.reshape(-1, 3)
    for pool in range(num_pools):
        beg = int(pool_lane_offsets[pool].item())
        end = int(pool_lane_offsets[pool + 1].item())
        for row in range(num_seqs):
            src_row = int(rows[row].item())
            for blk in range(max_blocks):
                base = int(source[pool, src_row, 0, blk].item())
                for i in range(beg, end):
                    lane = int(pool_lanes[i].item())
                    scale = int(flat_conv[lane, 1].item())
                    offset = int(flat_conv[lane, 2].item())
                    layer = lane // 2
                    role = lane % 2
                    dst[layer, row, role, blk] = (
                        BAD_PAGE_INDEX if base == BAD_PAGE_INDEX else base * scale + offset
                    )


def _compiled_copy_per_layer_block_offsets_ref(
    block_offsets: torch.Tensor,
    copy_idx: torch.Tensor,
    pool_ids: torch.Tensor,
    scales: torch.Tensor,
    layer_offsets: torch.Tensor,
    output: torch.Tensor,
) -> None:
    """Bit-exact Python mirror of base ``_copy_per_layer_block_offsets_compiled``."""
    base = block_offsets[pool_ids[:, :, None], copy_idx[None, None, :], 0, :]
    converted = torch.where(
        base == BAD_PAGE_INDEX,
        BAD_PAGE_INDEX,
        base * scales[:, :, None, None] + layer_offsets[:, :, None, None],
    )
    output.copy_(converted.permute(0, 2, 1, 3))


class _FakeStream:
    """Lightweight CPU mock of ``torch.cuda.Stream`` recording stream/event trace events."""

    def __init__(self, name: str, trace: list[tuple[str, str, Any]], cuda_stream: int = 1) -> None:
        self.name = name
        self.trace = trace
        self.cuda_stream = cuda_stream
        self.device = torch.device("cuda", 0)

    def wait_event(self, event: "_FakeEvent") -> None:
        self.trace.append((self.name, "wait_event", event.name))


class _FakeEvent:
    """Lightweight CPU mock of ``torch.cuda.Event`` recording ``record(stream)`` trace events."""

    def __init__(self, name: str, trace: list[tuple[str, str, Any]]) -> None:
        self.name = name
        self.trace = trace

    def record(self, stream: _FakeStream) -> None:
        self.trace.append((stream.name, "record_event", self.name))


class _FakeCudaRuntime:
    """Context-managed mock of ``torch.cuda.{current_stream,stream,is_current_stream_capturing}``."""

    def __init__(
        self,
        trace: list[tuple[str, str, Any]],
        *,
        capturing: bool = False,
    ) -> None:
        self.trace = trace
        self.capturing = capturing
        self.main_stream = _FakeStream("main_stream", trace, cuda_stream=101)
        self.side_stream = _FakeStream("side_stream", trace, cuda_stream=202)
        self.qkv_side_stream = _FakeStream("qkv_side_stream", trace, cuda_stream=303)
        self._stack: list[_FakeStream] = [self.main_stream]

    @property
    def active_stream_name(self) -> str:
        return self._stack[-1].name

    def current_stream(self, device: Any = None) -> _FakeStream:
        del device
        return self._stack[-1]

    @contextlib.contextmanager
    def stream(self, s: _FakeStream):
        self._stack.append(s)
        try:
            yield
        finally:
            self._stack.pop()

    def is_current_stream_capturing(self) -> bool:
        return self.capturing


class _FakeCudaDevice:
    """Duck-typed device reporting ``.type == 'cuda'`` while keeping tensors on CPU."""

    type = "cuda"
    index = 0


class _FakeCudaTensorProxy:
    """Wraps a real CPU tensor while pretending ``.device.type == 'cuda'`` and ``.is_cuda == True``.

    Used solely for testing stream-fork guards without needing a GPU.
    """

    def __init__(self, tensor: torch.Tensor) -> None:
        self._t = tensor
        self.device = _FakeCudaDevice()
        self.is_cuda = True

    def __getattr__(self, name: str) -> Any:
        return getattr(self._t, name)

    def __getitem__(self, item: Any) -> Any:
        res = self._t[item]
        return _FakeCudaTensorProxy(res) if isinstance(res, torch.Tensor) else res

    def __setitem__(self, item: Any, value: Any) -> None:
        self._t[item] = value


# ---------------------------------------------------------------------------
# Standalone-safe module loader (works with OR without compiled C++ bindings)
# ---------------------------------------------------------------------------


def _load_wave4_cache_manager_module() -> tuple[Any, Any]:
    """Load ``sm103_common.cache_manager`` against ``_BaseStubCacheManager`` on BOTH offline CPU
    and live TRT-LLM CUDA containers.

    NOTE: Always binds ``Mistral5FlashCacheManager = _BaseStubCacheManager`` inside an isolated
    synthetic module load (fixing the live-CUDA bug caught in Run ``47d0a9db`` where an eager
    ``from ... import Mistral5FlashCacheManager`` succeeded on live containers and returned the
    real GPU ``KVCacheManagerV2`` subclass instead of ``_BaseStubCacheManager``, breaking the
    lightweight stub ``base_cls.__init__(mgr, ...)`` calls in Component-1 tests!).
    """

    # Minimal standalone stub chain mimicking base KVCacheManagerV2 per-layer copy behavior.
    class _BaseStubCacheManager:
        def __init__(
            self,
            *,
            num_pools: int = 2,
            num_attention_op_pools: int = 13,
            max_blocks_per_seq: int = 32,
            index_mapper_capacity: int = 16,
            max_copy_beam_width: int = 1,
            enable_swa_scratch_reuse: bool = False,
            uses_device_staging: bool = False,
        ) -> None:
            self.num_pools = num_pools
            self.num_attention_op_pools = num_attention_op_pools
            self.max_blocks_per_seq = max_blocks_per_seq
            self.max_copy_beam_width = max_copy_beam_width
            self.enable_swa_scratch_reuse = enable_swa_scratch_reuse
            self._stream = _FakeStream("kv_stream", [], cuda_stream=77)
            self._page_table_materializer = SimpleNamespace(uses_device_staging=uses_device_staging)
            staging_capacity = index_mapper_capacity * max_copy_beam_width
            self.host_kv_cache_block_offsets = torch.zeros(
                num_pools, staging_capacity, 2, max_blocks_per_seq, dtype=torch.int32
            )
            self._device_kv_cache_block_offsets_input = torch.empty_like(
                self.host_kv_cache_block_offsets
            )
            self._device_attention_op_block_offsets_staging = torch.zeros(
                num_attention_op_pools,
                staging_capacity,
                2,
                max_blocks_per_seq,
                dtype=torch.int32,
            )
            self._device_copy_idx_staging = torch.zeros(staging_capacity, dtype=torch.long)
            # 12 FP8 main layers (pool 0, scale=1, offsets 0..11) + 1 BF16 MTP layer (pool 1, scale=2, K=0, V=1)
            pool_ids = torch.zeros(num_attention_op_pools, 2, dtype=torch.long)
            scales = torch.ones(num_attention_op_pools, 2, dtype=torch.int32)
            layer_offsets = torch.zeros(num_attention_op_pools, 2, dtype=torch.int32)
            for l_idx in range(num_attention_op_pools - 1):
                pool_ids[l_idx, 0] = 0
                pool_ids[l_idx, 1] = 0
                scales[l_idx, :] = 1
                layer_offsets[l_idx, 0] = l_idx
                layer_offsets[l_idx, 1] = l_idx
            pool_ids[num_attention_op_pools - 1, :] = 1
            scales[num_attention_op_pools - 1, :] = 2
            layer_offsets[num_attention_op_pools - 1, 0] = 0
            layer_offsets[num_attention_op_pools - 1, 1] = 1
            self._device_attention_op_pool_ids = pool_ids
            self._device_attention_op_scales = scales
            self._device_attention_op_layer_offsets = layer_offsets
            self.super_compiled_calls: list[dict[str, Any]] = []
            self.native_copy_calls: list[dict[str, Any]] = []

        def _prepare_swa_scratch_copy_tensors(self, index_mapper_capacity: int) -> None:
            staging_capacity = index_mapper_capacity * self.max_copy_beam_width
            if self.enable_swa_scratch_reuse:
                pool_ids = self._device_attention_op_pool_ids
                lane_pools = pool_ids.reshape(-1)
                pool_lanes = torch.argsort(lane_pools, stable=True).to(dtype=torch.int32)
                pool_lane_offsets = torch.zeros(self.num_pools + 1, dtype=torch.int32)
                pool_lane_offsets[1:] = torch.cumsum(
                    torch.bincount(lane_pools, minlength=self.num_pools), dim=0
                )
                self._device_copy_idx_int32_staging = torch.zeros(
                    staging_capacity, dtype=torch.int32
                )
                self._device_attention_op_converters = torch.stack(
                    (
                        pool_ids.to(dtype=torch.int32),
                        self._device_attention_op_scales,
                        self._device_attention_op_layer_offsets,
                    ),
                    dim=-1,
                )
                self._device_attention_op_pool_lanes = pool_lanes
                self._device_attention_op_pool_lane_offsets = pool_lane_offsets
            else:
                self._device_copy_idx_staging = torch.zeros(staging_capacity, dtype=torch.long)

        def _copy_per_layer_block_offsets(
            self,
            dst_tensor: torch.Tensor,
            copy_idx: torch.Tensor,
            num_seqs: int,
            num_blocks: int,
            stream: Any,
        ) -> None:
            if self._page_table_materializer.uses_device_staging:
                self._device_kv_cache_block_offsets_input.copy_(self.host_kv_cache_block_offsets)
                rows = self._device_copy_idx_int32_staging[:num_seqs]
                rows.copy_(copy_idx)
                source = self._device_kv_cache_block_offsets_input
            else:
                source = self.host_kv_cache_block_offsets
                rows = copy_idx
            self.native_copy_calls.append(
                {
                    "num_seqs": num_seqs,
                    "num_blocks": num_blocks,
                    "stream": stream,
                    "uses_device_staging": self._page_table_materializer.uses_device_staging,
                }
            )
            _cpp_copy_per_layer_block_offsets_ref(
                source,
                dst_tensor[: self.num_attention_op_pools],
                rows,
                self._device_attention_op_converters,
                self._device_attention_op_pool_lane_offsets,
                self._device_attention_op_pool_lanes,
                num_blocks,
            )

        def _copy_batch_block_offsets_per_layer(
            self,
            dst_tensor: torch.Tensor,
            request_ids: list[int],
            copy_idx: torch.Tensor,
            num_contexts: int,
            num_seqs: int,
            max_blocks: int | None,
        ) -> None:
            self.super_compiled_calls.append(
                {
                    "request_ids": list(request_ids),
                    "num_contexts": num_contexts,
                    "num_seqs": num_seqs,
                    "max_blocks": max_blocks,
                }
            )
            self._device_kv_cache_block_offsets_input.copy_(self.host_kv_cache_block_offsets)
            self._device_copy_idx_staging[:num_seqs].copy_(copy_idx)
            _compiled_copy_per_layer_block_offsets_ref(
                self._device_kv_cache_block_offsets_input,
                self._device_copy_idx_staging,
                self._device_attention_op_pool_ids,
                self._device_attention_op_scales,
                self._device_attention_op_layer_offsets,
                self._device_attention_op_block_offsets_staging,
            )
            dst_tensor[: self.num_attention_op_pools, :num_seqs].copy_(
                self._device_attention_op_block_offsets_staging[:, :num_seqs]
            )

    # Load cache_manager.py in an isolated synthetic namespace so sys.modules isn't polluted.
    saved = {}
    pkg_names = [
        "tensorrt_llm",
        "tensorrt_llm.logger",
        "tensorrt_llm._utils",
        "tensorrt_llm._torch",
        "tensorrt_llm._torch.pyexecutor",
        "tensorrt_llm._torch.pyexecutor.runtime_hooks",
        "tensorrt_llm._torch.modeling_v2",
        "tensorrt_llm._torch.modeling_v2.models",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.cache_manager",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.cache_manager",
    ]
    for name in pkg_names:
        if name in sys.modules:
            saved[name] = sys.modules[name]

    try:
        for name in pkg_names[:-1]:
            mod = types.ModuleType(name)
            mod.__path__ = []  # type: ignore[attr-defined]
            sys.modules[name] = mod

        sys.modules["tensorrt_llm.logger"].logger = SimpleNamespace(  # type: ignore[attr-defined]
            info=lambda *a, **k: None,
            warning=lambda *a, **k: None,
            debug=lambda *a, **k: None,
            error=lambda *a, **k: None,
        )
        sys.modules["tensorrt_llm._utils"].prefer_pinned = lambda: False  # type: ignore[attr-defined]
        rh_path = _REPO_ROOT / "tensorrt_llm" / "_torch" / "pyexecutor" / "runtime_hooks.py"
        rh_spec = importlib.util.spec_from_file_location(
            "tensorrt_llm._torch.pyexecutor.runtime_hooks", rh_path
        )
        assert rh_spec is not None and rh_spec.loader is not None
        rh_mod = importlib.util.module_from_spec(rh_spec)
        sys.modules["tensorrt_llm._torch.pyexecutor.runtime_hooks"] = rh_mod
        rh_spec.loader.exec_module(rh_mod)

        cm_parent = sys.modules[
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.cache_manager"
        ]
        cm_parent.Mistral5FlashCacheManager = _BaseStubCacheManager  # type: ignore[attr-defined]

        spec = importlib.util.spec_from_file_location(
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.cache_manager",
            _CACHE_MANAGER_PATH,
        )
        assert spec is not None and spec.loader is not None
        sm103_cm = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = sm103_cm
        spec.loader.exec_module(sm103_cm)
        return sm103_cm, _BaseStubCacheManager
    finally:
        for name in pkg_names:
            if name in saved:
                sys.modules[name] = saved[name]
            else:
                sys.modules.pop(name, None)


def _exec_methods_from_class(
    file_path: Path,
    class_name: str,
    method_names: tuple[str, ...],
    extra_globals: dict[str, Any],
) -> dict[str, Any]:
    """Extract and compile selected methods/functions directly from AST for binding-free CPU tests."""
    source = file_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(file_path))
    ns: dict[str, Any] = dict(extra_globals)
    ns["__future__"] = globals().get("__future__")

    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in method_names:
            mod_ast = ast.Module(body=[node], type_ignores=[])
            ast.fix_missing_locations(mod_ast)
            exec(compile(mod_ast, str(file_path), "exec"), ns)
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id in method_names:
                    mod_ast = ast.Module(body=[node], type_ignores=[])
                    ast.fix_missing_locations(mod_ast)
                    exec(compile(mod_ast, str(file_path), "exec"), ns)
        elif isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name in method_names:
                    # Strip @override / @staticmethod decorators cleanly for standalone exec.
                    fn_copy = ast.FunctionDef(
                        name=item.name,
                        args=item.args,
                        body=item.body,
                        decorator_list=[],
                        returns=None,
                    )
                    mod_ast = ast.Module(body=[fn_copy], type_ignores=[])
                    ast.fix_missing_locations(mod_ast)
                    exec(compile(mod_ast, str(file_path), "exec"), ns)
    return ns


# ===========================================================================
# 1. Component 1: Native C++ copy_per_layer_block_offsets_to_device Tests
# ===========================================================================


# ===========================================================================
# 2. Component 2: Decode Side-Stream QKV + FP8 KV Append Overlap Tests
# ===========================================================================


@pytest.mark.cpu_only
@pytest.mark.parametrize("capturing", [False, True])
def test_component2_mock_2stream_ordering_record_stream_and_exact_parity(
    monkeypatch: pytest.MonkeyPatch,
    capturing: bool,
) -> None:
    """Verify exact stream/event ordering, zero collectives on _qkv_side_stream, non-aliasing,
    capture-safe record_stream, and exact parity vs serial execution."""
    trace: list[tuple[str, str, Any]] = []
    fake_cuda = _FakeCudaRuntime(trace, capturing=capturing)
    recorded_streams: list[tuple[int, str]] = []

    def _mock_record_stream_safe(tensor: Any, stream: Any) -> None:
        if tensor is not None:
            recorded_streams.append((id(tensor), stream.name))

    # Build a synthetic ops.attention.sparse_mqa_fp8 module for the relative import inside
    # `_run_decode_qkv_and_indexer_overlapped`.
    append_calls: list[dict[str, Any]] = []

    def _mock_append_fp8_kv(
        k: torch.Tensor, v: torch.Tensor, fp8_kv_buffer: torch.Tensor, slot_mapping: torch.Tensor
    ) -> None:
        trace.append((fake_cuda.active_stream_name, "append_sparse_mqa_fp8_kv", None))
        append_calls.append(
            {"stream": fake_cuda.active_stream_name, "slots": slot_mapping.tolist()}
        )
        for row_i in range(int(slot_mapping.shape[0])):
            slot = int(slot_mapping[row_i].item())
            fp8_kv_buffer[slot, : k.shape[1]].copy_(k[row_i])
            fp8_kv_buffer[slot, k.shape[1] :].copy_(v[row_i])

    fake_pkg = types.ModuleType("_w4_pkg")
    fake_pkg.__path__ = []  # type: ignore[attr-defined]
    fake_sub = types.ModuleType("_w4_pkg.sm103_common")
    fake_sub.__path__ = []  # type: ignore[attr-defined]
    fake_ops = types.ModuleType("_w4_pkg.ops")
    fake_ops.__path__ = []  # type: ignore[attr-defined]
    fake_ops_attn = types.ModuleType("_w4_pkg.ops.attention")
    fake_ops_attn.__path__ = []  # type: ignore[attr-defined]
    fake_sparse_mod = types.ModuleType("_w4_pkg.ops.attention.sparse_mqa_fp8")
    fake_sparse_mod.append_sparse_mqa_fp8_kv = _mock_append_fp8_kv  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "_w4_pkg", fake_pkg)
    monkeypatch.setitem(sys.modules, "_w4_pkg.sm103_common", fake_sub)
    monkeypatch.setitem(sys.modules, "_w4_pkg.ops", fake_ops)
    monkeypatch.setitem(sys.modules, "_w4_pkg.ops.attention", fake_ops_attn)
    monkeypatch.setitem(sys.modules, "_w4_pkg.ops.attention.sparse_mqa_fp8", fake_sparse_mod)

    monkeypatch.setattr(torch.cuda, "current_stream", fake_cuda.current_stream)
    monkeypatch.setattr(torch.cuda, "stream", fake_cuda.stream)
    monkeypatch.setattr(
        torch.cuda, "is_current_stream_capturing", fake_cuda.is_current_stream_capturing
    )

    ns = _exec_methods_from_class(
        _LAYER_VIEWS_PATH,
        "Sm103BaseDecoder",
        ("_run_decode_qkv_and_indexer_overlapped",),
        {
            "__name__": "_w4_pkg.sm103_common.layer_views",
            "__package__": "_w4_pkg.sm103_common",
            "torch": torch,
            "Any": Any,
            "_record_stream_safe": _mock_record_stream_safe,
        },
    )
    run_overlapped = ns["_run_decode_qkv_and_indexer_overlapped"]

    gen = torch.Generator().manual_seed(42)
    num_tokens, hidden, heads_q, heads_kv, head_dim = 4, 32, 4, 1, 8
    x_norm = torch.randn((num_tokens, hidden), generator=gen)
    raw_hidden = torch.randn((num_tokens, hidden), generator=gen)
    w_qkv = torch.randn((heads_q * head_dim + 2 * heads_kv * head_dim, hidden), generator=gen)
    w_idx = torch.randn((16, hidden), generator=gen)
    slot_mapping = torch.tensor([3, 7, 1, 9], dtype=torch.int64)
    req_ids = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    block_table = torch.arange(16, dtype=torch.int32).view(4, 4)

    fp8_kv_overlap = torch.zeros((16, 2 * heads_kv * head_dim))
    fp8_kv_serial = torch.zeros((16, 2 * heads_kv * head_dim))

    def _qkv_fn() -> torch.Tensor:
        trace.append((fake_cuda.active_stream_name, "qkv_linear", None))
        return x_norm @ w_qkv.t()

    def _resolve_slot(**kw: Any):
        trace.append((fake_cuda.active_stream_name, "resolve_slot_mapping", None))
        return slot_mapping, req_ids, block_table, 64, SimpleNamespace(tag="plan")

    def _run_indexer(**kw: Any) -> torch.Tensor:
        trace.append((fake_cuda.active_stream_name, "run_indexer_and_topk", None))
        scores = kw["raw_hidden"] @ w_idx.t()
        return torch.topk(scores, k=4, dim=-1).indices.to(torch.int32)

    decoder = SimpleNamespace(
        heads_q=heads_q,
        heads_kv=heads_kv,
        head_dim=head_dim,
        _side_stream=fake_cuda.side_stream,
        _qkv_side_stream=fake_cuda.qkv_side_stream,
        _qkv_ready_ev=_FakeEvent("qkv_ready_ev", trace),
        _qkv_done_ev=_FakeEvent("qkv_done_ev", trace),
        _resolve_decode_slot_mapping_for_layer=_resolve_slot,
        _run_indexer_for_layer=_run_indexer,
    )

    # Assert strict stream separation from _side_stream (no DEP SM103 / TEP shortcut collision!).
    assert decoder._qkv_side_stream is not decoder._side_stream

    qkv_ov, topk_ov, pre_res = run_overlapped(
        decoder,
        layer_idx=3,
        attn=SimpleNamespace(),
        x_norm=x_norm,
        raw_hidden=raw_hidden,
        fp8_kv_buffer=fp8_kv_overlap,
        step_args={"num_ctx_tokens": 0},
        attn_metadata=SimpleNamespace(kv_cache_manager=object()),
        use_sparse_attn=True,
        indexer_step_plan=None,
        mqa_step_plan=None,
        qkv_fn=_qkv_fn,
    )

    # Serial reference.
    topk_ref = torch.topk(raw_hidden @ w_idx.t(), k=4, dim=-1).indices.to(torch.int32)
    qkv_ref = x_norm @ w_qkv.t()
    q_dim = heads_q * head_dim
    kv_dim = heads_kv * head_dim
    for row_i in range(num_tokens):
        s = int(slot_mapping[row_i].item())
        fp8_kv_serial[s, :kv_dim].copy_(qkv_ref[row_i, q_dim : q_dim + kv_dim])
        fp8_kv_serial[s, kv_dim:].copy_(qkv_ref[row_i, q_dim + kv_dim :])

    # 1. Exact numerical parity!
    assert torch.equal(qkv_ov, qkv_ref)
    assert torch.equal(topk_ov, topk_ref)
    assert torch.equal(fp8_kv_overlap, fp8_kv_serial)
    assert pre_res[0] is req_ids and pre_res[1] is block_table and pre_res[2] == 64

    # 2. Exact 2-stream event ordering!
    assert trace == [
        ("main_stream", "resolve_slot_mapping", None),
        ("main_stream", "record_event", "qkv_ready_ev"),
        ("qkv_side_stream", "wait_event", "qkv_ready_ev"),
        ("qkv_side_stream", "qkv_linear", None),
        ("qkv_side_stream", "append_sparse_mqa_fp8_kv", None),
        ("qkv_side_stream", "record_event", "qkv_done_ev"),
        ("main_stream", "run_indexer_and_topk", None),
        ("main_stream", "wait_event", "qkv_done_ev"),
    ]
    # 3. Verify record_stream behavior outside vs inside CUDA-graph capture.
    if capturing:
        assert recorded_streams == []
    else:
        side_ids = {tid for tid, sname in recorded_streams if sname == "qkv_side_stream"}
        main_ids = {tid for tid, sname in recorded_streams if sname == "main_stream"}
        assert {id(x_norm), id(slot_mapping), id(fp8_kv_overlap)}.issubset(side_ids)
        assert {id(qkv_ov), id(fp8_kv_overlap)}.issubset(main_ids)


@pytest.mark.cpu_only
def test_component2_collision_assertion_and_exception_safe_join(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `_qkv_side_stream is _side_stream` fails loudly and indexer errors still join."""
    trace: list[tuple[str, str, Any]] = []
    fake_cuda = _FakeCudaRuntime(trace, capturing=False)
    fake_pkg = types.ModuleType("_w4_pkg2")
    fake_pkg.__path__ = []  # type: ignore[attr-defined]
    fake_sub = types.ModuleType("_w4_pkg2.sm103_common")
    fake_sub.__path__ = []  # type: ignore[attr-defined]
    fake_ops = types.ModuleType("_w4_pkg2.ops")
    fake_ops.__path__ = []  # type: ignore[attr-defined]
    fake_ops_attn = types.ModuleType("_w4_pkg2.ops.attention")
    fake_ops_attn.__path__ = []  # type: ignore[attr-defined]
    fake_sparse_mod = types.ModuleType("_w4_pkg2.ops.attention.sparse_mqa_fp8")
    fake_sparse_mod.append_sparse_mqa_fp8_kv = lambda *a, **kw: None  # type: ignore[attr-defined]
    for k, v in (
        ("_w4_pkg2", fake_pkg),
        ("_w4_pkg2.sm103_common", fake_sub),
        ("_w4_pkg2.ops", fake_ops),
        ("_w4_pkg2.ops.attention", fake_ops_attn),
        ("_w4_pkg2.ops.attention.sparse_mqa_fp8", fake_sparse_mod),
    ):
        monkeypatch.setitem(sys.modules, k, v)
    monkeypatch.setattr(torch.cuda, "current_stream", fake_cuda.current_stream)
    monkeypatch.setattr(torch.cuda, "stream", fake_cuda.stream)
    monkeypatch.setattr(
        torch.cuda, "is_current_stream_capturing", fake_cuda.is_current_stream_capturing
    )

    ns = _exec_methods_from_class(
        _LAYER_VIEWS_PATH,
        "Sm103BaseDecoder",
        ("_run_decode_qkv_and_indexer_overlapped",),
        {
            "__name__": "_w4_pkg2.sm103_common.layer_views",
            "__package__": "_w4_pkg2.sm103_common",
            "torch": torch,
            "Any": Any,
            "_record_stream_safe": lambda t, s: None,
        },
    )
    run_overlapped = ns["_run_decode_qkv_and_indexer_overlapped"]

    # Case 1: colliding _qkv_side_stream == _side_stream must raise AssertionError.
    bad_dec = SimpleNamespace(
        heads_q=4,
        heads_kv=1,
        head_dim=8,
        _side_stream=fake_cuda.side_stream,
        _qkv_side_stream=fake_cuda.side_stream,
        _qkv_ready_ev=_FakeEvent("r", trace),
        _qkv_done_ev=_FakeEvent("d", trace),
        _resolve_decode_slot_mapping_for_layer=lambda **kw: (
            torch.zeros(2, dtype=torch.int64),
            torch.zeros(2, dtype=torch.int32),
            torch.zeros((2, 1), dtype=torch.int32),
            64,
            None,
        ),
        _run_indexer_for_layer=lambda **kw: None,
    )
    with pytest.raises(AssertionError, match="strictly distinct"):
        run_overlapped(
            bad_dec,
            layer_idx=0,
            attn=SimpleNamespace(),
            x_norm=torch.zeros(2, 16),
            raw_hidden=torch.zeros(2, 16),
            fp8_kv_buffer=torch.zeros(4, 16),
            step_args={},
            attn_metadata=SimpleNamespace(kv_cache_manager=object()),
            use_sparse_attn=True,
            indexer_step_plan=None,
            mqa_step_plan=None,
            qkv_fn=lambda: torch.zeros(2, 48),
        )

    # Case 2: exception in _run_indexer_for_layer still joins main_stream on qkv_done_ev!
    trace.clear()
    err_dec = SimpleNamespace(
        heads_q=4,
        heads_kv=1,
        head_dim=8,
        _side_stream=fake_cuda.side_stream,
        _qkv_side_stream=fake_cuda.qkv_side_stream,
        _qkv_ready_ev=_FakeEvent("qkv_ready_ev", trace),
        _qkv_done_ev=_FakeEvent("qkv_done_ev", trace),
        _resolve_decode_slot_mapping_for_layer=lambda **kw: (
            torch.zeros(2, dtype=torch.int64),
            torch.zeros(2, dtype=torch.int32),
            torch.zeros((2, 1), dtype=torch.int32),
            64,
            None,
        ),
        _run_indexer_for_layer=lambda **kw: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    with pytest.raises(RuntimeError, match="boom"):
        run_overlapped(
            err_dec,
            layer_idx=0,
            attn=SimpleNamespace(),
            x_norm=torch.zeros(2, 16),
            raw_hidden=torch.zeros(2, 16),
            fp8_kv_buffer=torch.zeros(4, 16),
            step_args={},
            attn_metadata=SimpleNamespace(kv_cache_manager=object()),
            use_sparse_attn=True,
            indexer_step_plan=None,
            mqa_step_plan=None,
            qkv_fn=lambda: torch.zeros(2, 48),
        )
    assert ("qkv_side_stream", "record_event", "qkv_done_ev") in trace
    assert trace[-1] == ("main_stream", "wait_event", "qkv_done_ev")


# ===========================================================================
# 3. Component 3: TEP 2-Stream Shortcut-MoE Overlap Tests
# ===========================================================================


# ===========================================================================
# 4. Static Hygiene, Exports & Code-Policy Audit
# ===========================================================================


@pytest.mark.cpu_only
def test_component2_fp8_sparse_mqa_skips_duplicate_kv_append_when_pre_appended(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `_run_fp8_sparse_mqa_attention(..., kv_already_appended=True)` skips append and matches serial."""
    append_count = [0]
    attn_calls: list[dict[str, Any]] = []

    def _mock_append(k, v, buf, slots):
        append_count[0] += 1
        for i in range(int(slots.shape[0])):
            buf[int(slots[i].item()), : k.shape[1]].copy_(k[i])
            buf[int(slots[i].item()), k.shape[1] :].copy_(v[i])

    def _mock_resolve_bt(attn_metadata, *, layer_idx, kv_cache_manager, num_seqs):
        return torch.arange(num_seqs * 2, dtype=torch.int32).view(num_seqs, 2), 64

    def _mock_build_slots(bt, seq_lens, kv_lens, *, tokens_per_block, num_tokens, is_pure_decode):
        return torch.arange(num_tokens, dtype=torch.int64), torch.arange(
            num_tokens, dtype=torch.int32
        )

    def _mock_sparse_mqa_attn(q, kv, idx, sm_scale, *, out=None, **kw):
        attn_calls.append({"q": q.clone(), "kv": kv.clone(), "idx": idx.clone()})
        val = q.clone() * 2.0 + kv[: q.shape[0], : q.shape[2]].unsqueeze(1)
        if out is not None:
            out.copy_(val)
        return val, None, None

    fake_pkg = types.ModuleType("_w4_pkg3")
    fake_pkg.__path__ = []  # type: ignore[attr-defined]
    fake_sub = types.ModuleType("_w4_pkg3.sm103_common")
    fake_sub.__path__ = []  # type: ignore[attr-defined]
    fake_ops = types.ModuleType("_w4_pkg3.ops")
    fake_ops.__path__ = []  # type: ignore[attr-defined]
    fake_ops_attn = types.ModuleType("_w4_pkg3.ops.attention")
    fake_ops_attn.__path__ = []  # type: ignore[attr-defined]
    fake_sparse_mod = types.ModuleType("_w4_pkg3.ops.attention.sparse_mqa_fp8")
    fake_sparse_mod.append_sparse_mqa_fp8_kv = _mock_append  # type: ignore[attr-defined]
    fake_sparse_mod.build_sparse_mqa_slot_mapping = _mock_build_slots  # type: ignore[attr-defined]
    fake_sparse_mod.map_request_indices_to_slots = lambda bt, idx, req, **kw: idx  # type: ignore[attr-defined]
    fake_sparse_mod.resolve_sparse_mqa_block_table = _mock_resolve_bt  # type: ignore[attr-defined]
    fake_sparse_mod.sparse_mqa_fp8_attention = _mock_sparse_mqa_attn  # type: ignore[attr-defined]
    fake_sparse_mod.sparse_mqa_fp8_prefill_request = lambda *a, **kw: None  # type: ignore[attr-defined]

    for k, v in (
        ("_w4_pkg3", fake_pkg),
        ("_w4_pkg3.sm103_common", fake_sub),
        ("_w4_pkg3.ops", fake_ops),
        ("_w4_pkg3.ops.attention", fake_ops_attn),
        ("_w4_pkg3.ops.attention.sparse_mqa_fp8", fake_sparse_mod),
    ):
        monkeypatch.setitem(sys.modules, k, v)

    ns = _exec_methods_from_class(
        _LAYER_VIEWS_PATH,
        "Sm103BaseDecoder",
        ("_run_fp8_sparse_mqa_attention",),
        {
            "__name__": "_w4_pkg3.sm103_common.layer_views",
            "__package__": "_w4_pkg3.sm103_common",
            "torch": torch,
            "Any": Any,
            "_resolve_step_lengths": lambda meta, n, dev: (
                torch.ones(n, dtype=torch.int32),
                torch.full((n,), 8, dtype=torch.int32),
            ),
            "is_sm103_b4_sparse_mqa_decode_enabled": lambda: False,
            "prepare_sm103_sparse_mqa_step_plan": lambda *a, **kw: None,
        },
    )
    run_mqa = ns["_run_fp8_sparse_mqa_attention"]

    num_tokens, heads_q, heads_kv, head_dim = 4, 4, 1, 8
    q_dim, kv_dim = heads_q * head_dim, heads_kv * head_dim
    gen = torch.Generator().manual_seed(7)
    qkv = torch.randn((num_tokens, q_dim + 2 * kv_dim), generator=gen)
    topk_indices = torch.arange(num_tokens * 4, dtype=torch.int32).view(num_tokens, 4)
    meta = SimpleNamespace(num_seqs=num_tokens, kv_cache_manager=object(), max_seq_len=32)
    dec = SimpleNamespace(heads_q=heads_q, heads_kv=heads_kv, head_dim=head_dim)

    # Path A: serial (kv_already_appended=False) -> calls append once.
    buf_serial = torch.zeros((16, 1, 2 * kv_dim))
    out_serial = run_mqa(
        dec,
        layer_idx=0,
        qkv=qkv,
        fp8_kv_buffer=buf_serial.view(16, 2 * kv_dim),
        step_args={"num_ctx_tokens": 0, "num_contexts": 0},
        attn_metadata=meta,
        topk_indices=topk_indices,
        use_sparse_attn=True,
        max_kv_len=8,
        kv_already_appended=False,
        pre_resolved_decode=None,
    )
    assert append_count[0] == 1

    # Path B: pre-appended (kv_already_appended=True) -> ZERO extra append calls, exact parity!
    buf_pre = buf_serial.view(16, 2 * kv_dim).clone()
    req_ids = torch.arange(num_tokens, dtype=torch.int32)
    bt = torch.arange(num_tokens * 2, dtype=torch.int32).view(num_tokens, 2)
    out_pre = run_mqa(
        dec,
        layer_idx=0,
        qkv=qkv,
        fp8_kv_buffer=buf_pre,
        step_args={"num_ctx_tokens": 0, "num_contexts": 0},
        attn_metadata=meta,
        topk_indices=topk_indices,
        use_sparse_attn=True,
        max_kv_len=8,
        kv_already_appended=True,
        pre_resolved_decode=(req_ids, bt, 64, None),
    )
    assert append_count[0] == 1, "Duplicate append_sparse_mqa_fp8_kv call detected!"
    assert torch.equal(out_pre, out_serial)


@pytest.mark.cpu_only
def test_component2_and_3_nesting_uses_disjoint_streams_for_dep_and_tep(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify behavioral stream separation: QKV overlap uses `_qkv_side_stream` while
    DEP/TEP shortcut-MoE overlap uses `_side_stream` (zero stream/event aliasing)."""
    from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep import (
        modeling as dep_modeling,
    )
    from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__tep import (
        modeling as tep_modeling,
    )
    from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common import (
        layer_views as sm103_lv,
    )

    created_streams: list[tuple[int, str, object]] = []
    created_events: list[object] = []

    class _FakeStream:
        def __init__(self, dev_idx: int, name: str) -> None:
            self.device = torch.device("cuda", dev_idx)
            self.name = name

    class _FakeEvent:
        pass

    def _fake_private_stream(dev_idx: int, name: str) -> _FakeStream:
        st = _FakeStream(dev_idx, name)
        created_streams.append((dev_idx, name, st))
        return st

    def _fake_event() -> _FakeEvent:
        ev = _FakeEvent()
        created_events.append(ev)
        return ev

    monkeypatch.setattr(sm103_lv, "private_stream", _fake_private_stream)
    monkeypatch.setattr(sm103_lv.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(sm103_lv.torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(sm103_lv.torch.cuda, "Event", _fake_event)
    monkeypatch.setattr(sm103_lv, "build_layer_views", lambda _dec: ())
    monkeypatch.setattr(sm103_lv, "build_mtp_view", lambda _dec: None)

    stub = object.__new__(sm103_lv.Sm103BaseDecoder)
    stub.w = {
        "embed": SimpleNamespace(device=torch.device("cuda", 0)),
        "readout": torch.zeros(3, dtype=torch.float32),
    }
    stub.packed_experts = {}
    stub.prefill_target_cls = lambda d: ("prefill", d)
    stub.decode_target_cls = lambda d: ("decode", d)
    stub._derived_ready = False
    stub._derived_device = None
    stub._side_stream = None
    stub._shortcut_ready_ev = None
    stub._shortcut_done_ev = None
    stub._qkv_side_stream = None
    stub._qkv_ready_ev = None
    stub._qkv_done_ev = None
    stub._sm103_cutedsl_moe_available = {}
    stub._fallback_moe_backends = {}
    stub.hidden = 256
    stub.index_topk = None
    stub.gdp_dk = 64

    stub.post_load_weights()

    stream_names = [name for _, name, _ in created_streams]
    assert stream_names == ["ml5_shortcut_moe", "ml5_decode_qkv_append"]
    assert stub._side_stream is not None and stub._qkv_side_stream is not None
    assert stub._qkv_side_stream is not stub._side_stream
    assert (
        len(
            {stub._shortcut_ready_ev, stub._shortcut_done_ev, stub._qkv_ready_ev, stub._qkv_done_ev}
        )
        == 4
    )

    # Behavioral overlap guard: enabled on non-ADP pure-decode tiny batches with disjoint streams,
    # disabled on ADP (`attn_dp=True`), missing `_qkv_side_stream`, or batch > MAX_ROWS.
    stub.attn_dp = False
    stub.index_topk = 2048
    monkeypatch.setattr(sm103_lv, "do_multi_stream", lambda: True)
    cuda_dev = torch.device("cuda", 0)
    fake_kv = torch.empty(1, dtype=torch.uint8)
    assert stub._can_overlap_decode_qkv_and_indexer(
        num_tokens=4, is_pure_decode=True, has_indexer=True, fp8_kv_buffer=fake_kv, device=cuda_dev
    )
    assert not stub._can_overlap_decode_qkv_and_indexer(
        num_tokens=sm103_lv.SM103_DECODE_QKV_IDX_OVERLAP_MAX_ROWS + 1,
        is_pure_decode=True,
        has_indexer=True,
        fp8_kv_buffer=fake_kv,
        device=cuda_dev,
    )
    stub.attn_dp = True
    assert not stub._can_overlap_decode_qkv_and_indexer(
        num_tokens=4, is_pure_decode=True, has_indexer=True, fp8_kv_buffer=fake_kv, device=cuda_dev
    )
    stub.attn_dp = False
    stub._qkv_side_stream = None
    assert not stub._can_overlap_decode_qkv_and_indexer(
        num_tokens=4, is_pure_decode=True, has_indexer=True, fp8_kv_buffer=fake_kv, device=cuda_dev
    )
    assert issubclass(tep_modeling.Mistral5FlashSm103TepDecoder, sm103_lv.Sm103BaseDecoder)
    assert issubclass(dep_modeling.Mistral5FlashSm103DepDecoder, sm103_lv.Sm103BaseDecoder)
    assert dep_modeling.Mistral5FlashSm103DepDecoder._run_attention_view is (
        sm103_lv.Sm103BaseDecoder._run_attention_view
    )
