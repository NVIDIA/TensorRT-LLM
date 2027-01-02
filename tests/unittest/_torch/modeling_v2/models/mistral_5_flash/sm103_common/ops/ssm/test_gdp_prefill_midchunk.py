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
"""CPU + CUDA unit tests for SM103 mid-chunk 1,024-token GDP snapshots (SM103).

Covers:
  1. ``Sm103MidchunkCacheManager`` subclassing ``Mistral5FlashCacheManager`` and passing
     ``RuntimeHooks`` / ``model_declared_kv_cache_manager_cls`` validation via
     ``get_sm103_runtime_hooks()``.
  2. Interior snapshot splitting in ``prepare_context_cache`` (moving interior points
     ``start < p < prompt_len`` to ``req.py_gdp_internal_points``, setting
     ``req.py_midchunk_snapshot_alignment`` and ``req.py_midchunk_pass_point``) and
     interaction with ``_get_forced_context_chunk_size`` so forced 1,024-token boundaries
     are lifted to full chunk sizes (4K / 8K+).
  3. Multi-snapshot slot reservation in ``prepare_resources`` (primary handle + borrowed
     ``_KVCache`` handles via ``self.impl.create_kv_cache(...)``), ascending-order
     ``cache.commit(tokens, ssm_from_pending=True)`` in ``update_context_resources``,
     borrowed-slot D2D state copy, graceful slot exhaustion / unfetched-snapshot cleanup,
     ``free_resources`` / ``_shutdown_caches`` resource hygiene, and
     ``sm103_default`` kill-switch delegation to ``super()``.
  4. Exact mathematical equivalence (``max_abs`` / ``l2_rel < 1e-4``) between 4x1024
     forced-chunked prefill and 1x4096 mid-chunked prefill for BOTH output tokens AND
     every interior 1,024-token SSM + 3-token causal-conv snapshot state (including
     ``resumed=True/False``, mixed-length batches, strided pools, ``snap_slot < 0`` skip,
     and short-offset ``off < W`` conv carry) on CPU and CUDA/SM10x FlashInfer.
  5. AST check verifying zero non-constexpr module globals in every ``@triton.jit`` kernel
     in ``sm103_common/ops/ssm/gdp_prefill_chunk.py`` and zero cross-family imports.
"""

from __future__ import annotations

import ast
import importlib.util
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch.nn import functional as F

_REPO_ROOT = Path(__file__).resolve().parents[9]
_ML5_DIR = _REPO_ROOT / "tensorrt_llm" / "_torch" / "modeling_v2" / "models" / "mistral_5_flash"
_CACHE_MANAGER_PATH = _ML5_DIR / "sm103_common" / "cache_manager.py"
_GDP_PREFILL_CHUNK_PATH = _ML5_DIR / "sm103_common" / "ops" / "ssm" / "gdp_prefill_chunk.py"
_RUNTIME_HOOKS_PATH = _REPO_ROOT / "tensorrt_llm" / "_torch" / "pyexecutor" / "runtime_hooks.py"


def _load_modules_for_test():
    """Import SM103 mid-chunk modules normally when bindings exist, else standalone for CPU hosts."""
    try:
        from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.cache_manager import (
            Mistral5FlashCacheManager,
        )
        from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common import (
            cache_manager as sm103_cm,
        )
        from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.ops.ssm import (
            gdp_prefill_chunk as sm103_gdp,
        )
        from tensorrt_llm._torch.pyexecutor._util import model_declared_kv_cache_manager_cls
        from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks
        from tensorrt_llm._torch.pyexecutor.scheduler.scheduler import (
            _get_forced_context_chunk_size,
            _is_midchunk_pass_point,
            _is_midchunk_snapshot_point,
        )

        return (
            Mistral5FlashCacheManager,
            sm103_cm,
            sm103_gdp,
            RuntimeHooks,
            model_declared_kv_cache_manager_cls,
            _get_forced_context_chunk_size,
            _is_midchunk_snapshot_point,
            _is_midchunk_pass_point,
        )
    except (ModuleNotFoundError, ImportError, RuntimeError) as exc:
        msg = str(exc)
        if not any(
            marker in msg
            for marker in ("tensorrt_llm.bindings", "No module named 'tensorrt_llm'", "libmpi")
        ):
            raise

    # Pure-Python CPU host without compiled C++ tensorrt_llm.bindings:
    # Load runtime_hooks.py, gdp_prefill_chunk.py, and sm103_common/cache_manager.py directly
    # with lightweight package stubs so every line of our Python & Triton-reference code executes.
    def _exec_from_path(mod_name: str, path: Path) -> types.ModuleType:
        spec = importlib.util.spec_from_file_location(mod_name, path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = module
        spec.loader.exec_module(module)
        return module

    runtime_hooks_mod = _exec_from_path("_standalone_runtime_hooks", _RUNTIME_HOOKS_PATH)
    RuntimeHooks = runtime_hooks_mod.RuntimeHooks

    class _StubMistral5FlashCacheManager:
        """Minimal base stub matching the super() methods Sm103MidchunkCacheManager wraps."""

        _supports_additional_snapshot_offsets = True
        provides_dsa_indexer_k_cache = True

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.enable_block_reuse = bool(kwargs.get("enable_block_reuse", True))
            self.is_draft = bool(kwargs.get("is_draft", False))
            self.local_num_mamba_layers = int(kwargs.get("local_num_mamba_layers", 2))
            self.kv_cache_map: dict[int, Any] = kwargs.get("kv_cache_map", {})
            self.impl = kwargs.get("impl")
            self.all_ssm_states: list[torch.Tensor] = kwargs.get("all_ssm_states", [])
            self.all_conv_states: list[torch.Tensor] = kwargs.get("all_conv_states", [])
            self._stream = kwargs.get("stream")
            self._super_calls: list[tuple[str, Any]] = []
            self._counted_commits: list[tuple[int, int]] = []
            self._periodic_interval = int(kwargs.get("periodic_snapshot_interval", 1024))

        def prepare_expect_snapshot_points(self, requests: list[Any]) -> None:
            self._super_calls.append(("prepare_expect_snapshot_points", len(requests)))
            for req in requests:
                if not self.enable_block_reuse:
                    req.expect_snapshot_points = []
                elif not getattr(req, "expect_snapshot_points", None):
                    req.expect_snapshot_points = list(
                        range(self._periodic_interval, req.prompt_len + 1, self._periodic_interval)
                    )

        def prepare_context_cache(self, req: Any, reuse_limit: int | None = None) -> int | None:
            self._super_calls.append(("prepare_context_cache", req.py_request_id))
            cache = self.kv_cache_map.get(req.py_request_id)
            if cache is None:
                return None
            return int(cache.num_committed_tokens)

        def prepare_resources(self, scheduled_batch: Any) -> None:
            self._super_calls.append(("prepare_resources", len(scheduled_batch.context_requests)))

        def update_context_resources(self, scheduled_batch: Any) -> None:
            self._super_calls.append(
                ("update_context_resources", len(scheduled_batch.context_requests))
            )
            for req in scheduled_batch.context_requests:
                cache = self.kv_cache_map.get(req.py_request_id)
                if cache is None or not cache.is_active:
                    continue
                if (
                    req.context_current_position in req.expect_snapshot_points
                    and req.context_current_position > cache.num_committed_tokens
                ):
                    cache.resize(None, req.context_current_position)
                    tokens = self._augment_tokens_for_block_reuse(
                        self._reuse_token_source(req),
                        req,
                        start=cache.num_committed_tokens,
                        end=req.context_current_position,
                    )
                    cache.commit(tokens, ssm_from_pending=False)
                elif req.context_current_position > cache.history_length:
                    cache.resize(None, req.context_current_position)

        def revert_unexecuted_context_chunk(self, req: Any) -> None:
            self._super_calls.append(("revert_unexecuted_context_chunk", req.py_request_id))

        def keep_context_allocation(self, req: Any) -> None:
            self._super_calls.append(("keep_context_allocation", req.py_request_id))

        def suspend_request(self, req: Any) -> None:
            self._super_calls.append(("suspend_request", req.py_request_id))
            cache = self.kv_cache_map.get(req.py_request_id)
            if cache is not None and cache.is_active:
                cache.suspend()

        def free_resources(self, request: Any, pin_on_release: bool = False) -> None:
            self._super_calls.append(("free_resources", request.py_request_id))

        def _shutdown_caches(self) -> None:
            self._super_calls.append(("_shutdown_caches", None))

        def _apply_branch_snapshot_point(
            self, request: Any, context_current_position: int | None = None
        ) -> None:
            self._super_calls.append(("_apply_branch_snapshot_point", request.py_request_id))

        def _merge_waiter_snapshot_points(self, request: Any) -> None:
            self._super_calls.append(("_merge_waiter_snapshot_points", request.py_request_id))

        def _format_branch_snapshot_counters(self) -> str:
            return "branch_snapshots_taken=0"

        def _reuse_token_source(self, req: Any) -> list[int]:
            return list(req.tokens)

        def _augment_tokens_for_block_reuse(
            self, tokens: Any, req: Any, start: int = 0, end: int | None = None
        ) -> list[int]:
            return list(tokens[start:end])

        def _count_snapshot_commit(self, req: Any, point: int) -> None:
            self._counted_commits.append((req.py_request_id, point))

    # Temporarily install minimal stub packages only for loading sm103_common/cache_manager.py.
    saved: dict[str, Any] = {}
    stub_names = [
        "tensorrt_llm",
        "tensorrt_llm._utils",
        "tensorrt_llm.logger",
        "tensorrt_llm._torch",
        "tensorrt_llm._torch.pyexecutor",
        "tensorrt_llm._torch.pyexecutor.runtime_hooks",
        "tensorrt_llm._torch.modeling_v2",
        "tensorrt_llm._torch.modeling_v2.models",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.cache_manager",
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common",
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
        )
        sys.modules["tensorrt_llm._torch.pyexecutor.runtime_hooks"] = runtime_hooks_mod
        sys.modules[
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.cache_manager"
        ].Mistral5FlashCacheManager = _StubMistral5FlashCacheManager  # type: ignore[attr-defined]

        sm103_cm = _exec_from_path(
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.cache_manager",
            _CACHE_MANAGER_PATH,
        )
        sm103_gdp = _exec_from_path(
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.ops.ssm.gdp_prefill_chunk",
            _GDP_PREFILL_CHUNK_PATH,
        )
    finally:
        for name, orig in saved.items():
            if orig is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = orig

    # Extract exact scheduler and runtime_hooks validation logic directly from repo source AST
    # so we test the real engine contracts even without compiled C++ bindings.
    sched_src = (
        _REPO_ROOT / "tensorrt_llm" / "_torch" / "pyexecutor" / "scheduler" / "scheduler.py"
    ).read_text()
    sched_tree = ast.parse(sched_src)
    sched_ns: dict[str, Any] = {"LlmRequest": Any}
    for fn_name in (
        "_is_midchunk_snapshot_point",
        "_is_midchunk_pass_point",
        "_get_forced_context_chunk_size",
    ):
        fn_node = next(
            n for n in sched_tree.body if isinstance(n, ast.FunctionDef) and n.name == fn_name
        )
        exec(compile(ast.Module(body=[fn_node], type_ignores=[]), "scheduler.py", "exec"), sched_ns)

    util_src = (_REPO_ROOT / "tensorrt_llm" / "_torch" / "pyexecutor" / "_util.py").read_text()
    util_tree = ast.parse(util_src)
    util_fn = next(
        n
        for n in util_tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "model_declared_kv_cache_manager_cls"
    )
    util_ns: dict[str, Any] = {
        "runtime_hooks_of": lambda m: getattr(m, "runtime_hooks", RuntimeHooks()),
        "logger": SimpleNamespace(info_once=lambda *a, **k: None),
    }
    exec(compile(ast.Module(body=[util_fn], type_ignores=[]), "_util.py", "exec"), util_ns)

    return (
        _StubMistral5FlashCacheManager,
        sm103_cm,
        sm103_gdp,
        RuntimeHooks,
        util_ns["model_declared_kv_cache_manager_cls"],
        sched_ns["_get_forced_context_chunk_size"],
        sched_ns["_is_midchunk_snapshot_point"],
        sched_ns["_is_midchunk_pass_point"],
    )


(
    Mistral5FlashCacheManager,
    sm103_cm,
    sm103_gdp,
    RuntimeHooks,
    model_declared_kv_cache_manager_cls,
    _get_forced_context_chunk_size,
    _is_midchunk_snapshot_point,
    _is_midchunk_pass_point,
) = _load_modules_for_test()

SM103_MIDCHUNK_SNAPSHOT_ALIGNMENT = sm103_cm.SM103_MIDCHUNK_SNAPSHOT_ALIGNMENT
MidchunkSnapshotPlan = sm103_cm.MidchunkSnapshotPlan
Sm103MidchunkCacheManager = sm103_cm.Sm103MidchunkCacheManager
get_sm103_runtime_hooks = sm103_cm.get_sm103_runtime_hooks
sm103_midchunk_snapshots_enabled = sm103_cm.sm103_midchunk_snapshots_enabled

gdp_prefill_chunk = sm103_gdp.gdp_prefill_chunk
gdp_prefill_flashinfer_chunk = sm103_gdp.gdp_prefill_flashinfer_chunk
save_midchunk_conv_snapshots = sm103_gdp.save_midchunk_conv_snapshots
_invoke_gdn_chunk_backend = sm103_gdp._invoke_gdn_chunk_backend


def _require_cuda() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    return torch.device("cuda")


def _require_sm10x_flashinfer() -> torch.device:
    device = _require_cuda()
    major, _minor = torch.cuda.get_device_capability(device)
    if major < 10:
        pytest.skip(f"Blackwell SM10x+ required for FlashInfer GDN prefill; got sm_{major}{_minor}")
    try:
        import flashinfer

        assert hasattr(flashinfer, "chunk_gated_delta_rule")
    except Exception as exc:
        pytest.skip(f"flashinfer.chunk_gated_delta_rule unavailable: {exc}")
    return device


# ---------------------------------------------------------------------------
# Lightweight V2 _KVCache / Pool / Request test doubles for CPU lifecycle tests
# ---------------------------------------------------------------------------


class _FakeSlotPool:
    """Tracks free SSM snapshot slots and borrowed handle lifecycle."""

    def __init__(self, free_slots: list[int], *, resume_ok: bool = True) -> None:
        self.free_slots = list(free_slots)
        self.resume_ok = resume_ok
        self.created_handles: list[_FakeKVCache] = []

    def acquire(self) -> int | None:
        if not self.free_slots:
            return None
        return self.free_slots.pop(0)

    def release(self, slot: int) -> None:
        assert slot not in self.free_slots, f"double-free of slot {slot}"
        self.free_slots.append(slot)

    def create_kv_cache(self, locality_domain_id: int | None = None) -> _FakeKVCache:
        handle = _FakeKVCache(
            slot_pool=self,
            locality_domain_id=locality_domain_id,
            is_active=False,
            is_borrowed=True,
        )
        self.created_handles.append(handle)
        return handle


@dataclass
class _FakeKVCache:
    slot_pool: _FakeSlotPool
    num_committed_tokens: int = 0
    history_length: int = 0
    is_active: bool = True
    locality_domain_id: int | None = None
    is_borrowed: bool = False
    pending_ssm_snapshot_slot: int | None = None
    closed: bool = False
    suspended: bool = False
    cuda_stream: int | None = None
    commits: list[tuple[int, int, bool, int | None]] = field(default_factory=list)

    def resume(self, cuda_stream: Any = None) -> bool:
        if not self.slot_pool.resume_ok:
            return False
        if isinstance(cuda_stream, int):
            self.cuda_stream = cuda_stream
        self.is_active = True
        self.suspended = False
        return True

    def suspend(self) -> None:
        self.is_active = False
        self.suspended = True

    def close(self) -> None:
        if self.pending_ssm_snapshot_slot is not None:
            self.release_ssm_snapshot_slot()
        self.is_active = False
        self.closed = True

    def acquire_ssm_snapshot_slot(self) -> int | None:
        assert self.is_active, "acquire_ssm_snapshot_slot requires active cache"
        assert self.pending_ssm_snapshot_slot is None, "only 1 pending slot per _KVCache"
        slot = self.slot_pool.acquire()
        if slot is not None:
            self.pending_ssm_snapshot_slot = slot
        return slot

    def release_ssm_snapshot_slot(self) -> None:
        if self.pending_ssm_snapshot_slot is not None:
            self.slot_pool.release(self.pending_ssm_snapshot_slot)
            self.pending_ssm_snapshot_slot = None

    def resize(
        self,
        capacity: int | None = None,
        history_length: int | None = None,
        *,
        complete_optional_recovery: bool = False,
    ) -> bool:
        del capacity, complete_optional_recovery
        if history_length is not None:
            self.history_length = history_length
        return True

    def commit(self, tokens: list[int], ssm_from_pending: bool = False) -> None:
        start = self.num_committed_tokens
        end = start + len(tokens)
        # Enforce V2 commit_min_snapshot invariant: commit must start or end at history_length!
        assert self.history_length in (start, end), (
            f"commit_min_snapshot violated: history={self.history_length}, range=[{start}, {end})"
        )
        if ssm_from_pending:
            assert self.pending_ssm_snapshot_slot is not None, (
                "commit(ssm_from_pending=True) without pending SSM snapshot slot"
            )
            used_slot = self.pending_ssm_snapshot_slot
            # Moving the pending slot into the radix tree clears pending_ssm_snapshot_slot.
            self.pending_ssm_snapshot_slot = None
        else:
            used_slot = None
        self.commits.append((start, end, ssm_from_pending, used_slot))
        self.num_committed_tokens = end
        if self.history_length < end:
            self.history_length = end


def _make_fake_request(
    req_id: int,
    prompt_len: int,
    *,
    current_pos: int = 0,
    chunk_size: int | None = None,
    snapshot_points: list[int] | None = None,
    is_first: bool = True,
    is_dummy: bool = False,
    is_disagg_gen: bool = False,
) -> SimpleNamespace:
    if snapshot_points is None:
        snapshot_points = list(range(1024, prompt_len + 1, 1024))
    if chunk_size is None:
        chunk_size = prompt_len - current_pos
    return SimpleNamespace(
        py_request_id=req_id,
        prompt_len=prompt_len,
        context_current_position=current_pos,
        context_remaining_length=prompt_len - current_pos,
        context_chunk_size=chunk_size,
        expect_snapshot_points=list(snapshot_points),
        is_first_context_chunk=is_first,
        is_dummy_request=is_dummy,
        is_disagg_generation_init_state=is_disagg_gen,
        tokens=list(range(prompt_len)),
        py_midchunk_snapshot_alignment=None,
        py_midchunk_pass_point=None,
        py_gdp_internal_points=None,
    )


def _make_manager(
    *,
    free_slots: list[int] | None = None,
    num_ssm_slots: int = 16,
    num_layers: int = 2,
    heads: int = 4,
    dv: int = 8,
    dk: int = 16,
    conv_dim: int = 12,
    conv_w: int = 3,
    enable_block_reuse: bool = True,
    is_draft: bool = False,
    resume_ok: bool = True,
) -> tuple[Sm103MidchunkCacheManager, _FakeSlotPool]:
    slot_pool = _FakeSlotPool(
        free_slots if free_slots is not None else list(range(2, num_ssm_slots)),
        resume_ok=resume_ok,
    )
    all_ssm = [
        torch.zeros((num_ssm_slots, heads, dv, dk), dtype=torch.float32) for _ in range(num_layers)
    ]
    all_conv = [
        torch.zeros((num_ssm_slots, conv_dim, conv_w), dtype=torch.bfloat16)
        for _ in range(num_layers)
    ]

    # Construct cleanly via object.__new__ when real Mistral5FlashCacheManager has heavy
    # C++ V2 __init__ requirements, or normal __init__ under the CPU stub.
    mgr = object.__new__(Sm103MidchunkCacheManager)
    mgr._midchunk_enabled = False
    mgr._midchunk_alignment = SM103_MIDCHUNK_SNAPSHOT_ALIGNMENT
    mgr._gdp_checkpoints = {}
    mgr._gdp_fetched = set()
    mgr._gdp_midchunk_snapshots_taken_total = 0
    mgr._gdp_midchunk_snapshots_skipped_total = 0
    mgr._active_midchunk_plan = None
    mgr.enable_block_reuse = enable_block_reuse
    mgr.is_draft = is_draft
    mgr.local_num_mamba_layers = num_layers
    mgr.kv_cache_map = {}
    mgr.impl = slot_pool
    mgr.all_ssm_states = all_ssm
    mgr.all_conv_states = all_conv
    mgr._stream = SimpleNamespace(cuda_stream=0)
    mgr._super_calls = []
    mgr._counted_commits = []
    mgr._branch_snapshot_points = {}
    mgr._waiter_snapshot_points = None
    mgr._branch_snapshots_taken_total = 0
    mgr._inflight_prefix_points_taken_total = 0
    mgr._midchunk_enabled = mgr._resolve_midchunk_enabled()

    # Bind lightweight helpers when running against real Mistral5FlashCacheManager without V2 C++ runtime.
    if (
        not hasattr(mgr, "_reuse_token_source")
        or Mistral5FlashCacheManager.__name__ == "Mistral5FlashCacheManager"
    ):
        mgr._reuse_token_source = lambda req: list(req.tokens)  # type: ignore[method-assign]
        mgr._augment_tokens_for_block_reuse = (  # type: ignore[method-assign]
            lambda tokens, req, start=0, end=None: list(tokens[start:end])
        )
        mgr._count_snapshot_commit = lambda req, point: mgr._counted_commits.append(  # type: ignore[method-assign]
            (req.py_request_id, point)
        )
    return mgr, slot_pool


def _causal_conv_prefill_ref(
    raw: torch.Tensor,
    weight: torch.Tensor,
    conv_pool: torch.Tensor,
    bounds: list[int],
    slots: list[int],
    resumed: list[bool],
) -> torch.Tensor:
    """Exact CPU reference for Mistral 5 Flash's bias-free SiLU causal conv prefill."""
    width = int(weight.shape[-1])
    out = torch.empty_like(raw)
    x = raw.T  # [C, T]
    out_t = out.T
    for start, end, slot, has_state in zip(bounds, bounds[1:], slots, resumed):
        if slot < 0:
            continue
        seq = x[:, start:end].float()
        hist = (
            conv_pool[slot, :, : width - 1].float()
            if has_state
            else torch.zeros((x.shape[0], width - 1), dtype=torch.float32, device=raw.device)
        )
        inputs = torch.cat((hist, seq), dim=1)
        res = sum(
            weight[:, tap : tap + 1].float() * inputs[:, tap : tap + (end - start)]
            for tap in range(width)
        )
        out_t[:, start:end] = F.silu(res).to(out.dtype)
        conv_pool[slot, :, : width - 1] = inputs[:, -(width - 1) :].to(conv_pool.dtype)
    return out


# ---------------------------------------------------------------------------
# 1. RuntimeHooks & Subclass Validation (CPU)
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
def test_runtime_hooks_and_subclass_validation() -> None:
    """Verify Sm103MidchunkCacheManager subclasses Mistral5FlashCacheManager and passes RuntimeHooks."""
    assert issubclass(Sm103MidchunkCacheManager, Mistral5FlashCacheManager)
    assert Sm103MidchunkCacheManager._supports_periodic_conversation_snapshots is True

    hooks = get_sm103_runtime_hooks()
    assert isinstance(hooks, RuntimeHooks)
    assert hooks.kv_cache_manager_cls is Sm103MidchunkCacheManager

    fake_model = SimpleNamespace(runtime_hooks=hooks)
    resolved = model_declared_kv_cache_manager_cls(fake_model, Mistral5FlashCacheManager)
    assert resolved is Sm103MidchunkCacheManager

    # Non-subclass must be rejected by model_declared_kv_cache_manager_cls.
    bad_model = SimpleNamespace(runtime_hooks=RuntimeHooks(kv_cache_manager_cls=dict))
    with pytest.raises(ValueError, match="not a subclass"):
        model_declared_kv_cache_manager_cls(bad_model, Mistral5FlashCacheManager)


# ---------------------------------------------------------------------------
# 2. Scheduler Hook, Interior Splitting, Multi-Snapshot Commit & Kill-Switch (CPU)
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
def test_copy_state_slot_stream_synchronization(monkeypatch) -> None:
    """[MID-M3] Verify _copy_state_slot waits on current_stream() via event and executes copies
    on cache.cuda_stream / self._stream whenever streams differ, and skips event sync when equal."""
    mgr, slot_pool = _make_manager(free_slots=[2, 3, 4], num_ssm_slots=6, num_layers=1)
    mgr.all_ssm_states[0][3].fill_(17.5)
    mgr.all_conv_states[0][3].fill_(3.25)

    events_log: list[tuple[str, Any]] = []

    class _FakeCudaStream:
        def __init__(self, handle: int, label: str) -> None:
            self.cuda_stream = handle
            self.label = label

        def wait_event(self, ev: Any) -> None:
            events_log.append(("wait_event", (self.label, ev.id)))

    class _FakeCudaEvent:
        _next_id = 0

        def __init__(self) -> None:
            type(self)._next_id += 1
            self.id = type(self)._next_id

        def record(self, stream: Any) -> None:
            events_log.append(("record", (self.id, stream.label)))

    class _FakeStreamCtx:
        def __init__(self, stream: Any) -> None:
            self.stream = stream

        def __enter__(self) -> Any:
            events_log.append(("enter_stream", self.stream.label))
            return self.stream

        def __exit__(self, *exc: Any) -> None:
            events_log.append(("exit_stream", self.stream.label))

    class _FakeCudaTensorProxy:
        """Minimal CUDA-tagged tensor wrapper delegating slot copies to real CPU tensors."""

        def __init__(self, backing: torch.Tensor, tag: str) -> None:
            self._backing = backing
            self._tag = tag
            self.device = torch.device("cuda", 0)

        def __getitem__(self, idx: int) -> Any:
            backing = self._backing
            tag = self._tag

            class _SlotView:
                def copy_(self, src: Any, non_blocking: bool = False) -> None:
                    events_log.append(("copy", (tag, idx, src._idx, non_blocking)))
                    backing[idx].copy_(src._backing[src._idx])

            view = _SlotView()
            view._backing = backing  # type: ignore[attr-defined]
            view._idx = idx  # type: ignore[attr-defined]
            return view

    mgr.all_ssm_states = [_FakeCudaTensorProxy(mgr.all_ssm_states[0], "ssm")]  # type: ignore[list-item]
    mgr.all_conv_states = [_FakeCudaTensorProxy(mgr.all_conv_states[0], "conv")]  # type: ignore[list-item]

    producer_stream = _FakeCudaStream(1001, "producer")
    cache_stream = _FakeCudaStream(2002, "cache_stream")
    mgr._stream = cache_stream

    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: producer_stream)
    monkeypatch.setattr(torch.cuda, "Event", _FakeCudaEvent)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: _FakeStreamCtx(s))
    monkeypatch.setattr(
        torch.cuda,
        "ExternalStream",
        lambda handle, device=None: _FakeCudaStream(handle, f"ext_{handle}"),
    )

    # Case 1: cache.cuda_stream matches self._stream (2002) != producer_stream (1001).
    cache = _FakeKVCache(slot_pool=slot_pool, cuda_stream=2002)
    mgr._copy_state_slot(2, 3, cache=cache)
    assert events_log == [
        ("record", (1, "producer")),
        ("wait_event", ("cache_stream", 1)),
        ("enter_stream", "cache_stream"),
        ("copy", ("ssm", 2, 3, True)),
        ("copy", ("conv", 2, 3, True)),
        ("exit_stream", "cache_stream"),
    ]
    assert torch.all(mgr.all_ssm_states[0]._backing[2] == 17.5)
    assert torch.all(mgr.all_conv_states[0]._backing[2] == 3.25)

    # Case 2: cache.cuda_stream is a distinct raw CUstream handle (3003) -> wraps ExternalStream.
    events_log.clear()
    cache_ext = _FakeKVCache(slot_pool=slot_pool, cuda_stream=3003)
    mgr._copy_state_slot(4, 3, cache=cache_ext)
    assert events_log == [
        ("record", (2, "producer")),
        ("wait_event", ("ext_3003", 2)),
        ("enter_stream", "ext_3003"),
        ("copy", ("ssm", 4, 3, True)),
        ("copy", ("conv", 4, 3, True)),
        ("exit_stream", "ext_3003"),
    ]
    assert torch.all(mgr.all_ssm_states[0]._backing[4] == 17.5)

    # Case 3: cache.cuda_stream == producer_stream (1001) -> no cross-stream event overhead.
    events_log.clear()
    mgr._stream = producer_stream
    cache_same = _FakeKVCache(slot_pool=slot_pool, cuda_stream=1001)
    mgr._copy_state_slot(5, 3, cache=cache_same)
    assert events_log == [
        ("copy", ("ssm", 5, 3, True)),
        ("copy", ("conv", 5, 3, True)),
    ]
    assert torch.all(mgr.all_ssm_states[0]._backing[5] == 17.5)

    # Case 4: cache.cuda_stream == 0 (default CUDA stream) while producer is non-default (1001).
    events_log.clear()
    default_stream = _FakeCudaStream(0, "default_0")
    monkeypatch.setattr(torch.cuda, "default_stream", lambda device=None: default_stream)
    mgr._stream = cache_stream
    cache_default = _FakeKVCache(slot_pool=slot_pool, cuda_stream=0)
    mgr._copy_state_slot(1, 3, cache=cache_default)
    assert events_log == [
        ("record", (3, "producer")),
        ("wait_event", ("default_0", 3)),
        ("enter_stream", "default_0"),
        ("copy", ("ssm", 1, 3, True)),
        ("copy", ("conv", 1, 3, True)),
        ("exit_stream", "default_0"),
    ]
    assert torch.all(mgr.all_ssm_states[0]._backing[1] == 17.5)


@pytest.mark.cpu_only
def test_midchunk_conv_order_of_operations_guard() -> None:
    """[MID-M1] Passing conv_raw/conv_pool to gdp_prefill_flashinfer_chunk must reject any
    interior snapshot with local_tok_offset < W (post-causal_conv_prefill overwrite hazard)
    and reject mismatched conv_raw/conv_pool arguments, while still allowing off >= W."""
    heads, m, dv, dk = 2, 3, 64, 128
    conv_dim = m * heads * (dv + dk) + heads * dk
    conv_w = 3
    tokens = 16

    raw = torch.randn(tokens, conv_dim, dtype=torch.bfloat16)
    convolved = torch.randn(tokens, conv_dim, dtype=torch.bfloat16)
    gate = torch.randn(tokens, heads * dv, dtype=torch.bfloat16)
    beta_raw = torch.randn(tokens, m * heads, dtype=torch.bfloat16)
    time_raw = torch.randn(tokens, heads, dtype=torch.bfloat16)
    neg_exp_a_log = -torch.ones(heads, dtype=torch.float32) * 0.2
    dt_bias = torch.zeros(heads, dtype=torch.float32)
    gdp_norm = torch.ones(heads * dv, dtype=torch.bfloat16)
    ssm_pool = torch.zeros((4, heads, dv, dk), dtype=torch.float32)
    conv_pool = torch.zeros((4, conv_dim, conv_w), dtype=torch.bfloat16)
    slots = torch.tensor([0], dtype=torch.int32)
    resumed = torch.tensor([True], dtype=torch.bool)
    bounds_3x = torch.tensor([0, tokens * 3], dtype=torch.int32)

    # Case 1: local_tok_offset = 2 < W = 3 with conv_raw + conv_pool -> MUST raise ValueError!
    short_plan = MidchunkSnapshotPlan.build([(0, 2, 1)], [tokens])
    with pytest.raises(ValueError, match="local_tok_offset < W=3"):
        gdp_prefill_flashinfer_chunk(
            convolved,
            gate,
            beta_raw,
            time_raw,
            neg_exp_a_log,
            dt_bias,
            gdp_norm,
            ssm_pool,
            slots,
            resumed,
            bounds_3x,
            heads=heads,
            g_clamp_value=20.0,
            gdp_eps=1e-6,
            midchunk_plan=short_plan,
            conv_raw=raw,
            conv_pool=conv_pool,
        )

    # Case 2: Passing only one of conv_raw / conv_pool -> MUST raise ValueError!
    safe_plan = MidchunkSnapshotPlan.build([(0, 8, 2)], [tokens])
    with pytest.raises(ValueError, match="both conv_raw and conv_pool"):
        gdp_prefill_flashinfer_chunk(
            convolved,
            gate,
            beta_raw,
            time_raw,
            neg_exp_a_log,
            dt_bias,
            gdp_norm,
            ssm_pool,
            slots,
            resumed,
            bounds_3x,
            heads=heads,
            g_clamp_value=20.0,
            gdp_eps=1e-6,
            midchunk_plan=safe_plan,
            conv_raw=raw,
            conv_pool=None,
        )

    # Case 3: off = 8 >= W = 3 with conv_raw + conv_pool -> safe (never reads conv_pool[live_slot]).
    conv_pool[0].fill_(99.0)  # Poison live_slot to prove it is never read.
    gdp_prefill_flashinfer_chunk(
        convolved,
        gate,
        beta_raw,
        time_raw,
        neg_exp_a_log,
        dt_bias,
        gdp_norm,
        ssm_pool,
        slots,
        resumed,
        bounds_3x,
        heads=heads,
        g_clamp_value=20.0,
        gdp_eps=1e-6,
        midchunk_plan=safe_plan,
        conv_raw=raw,
        conv_pool=conv_pool,
    )
    assert torch.equal(conv_pool[2], raw[8 - conv_w : 8].T)

    # Case 4: Explicit save_midchunk_conv_snapshots BEFORE causal_conv_prefill succeeds for off < W
    # when conv_raw/conv_pool are omitted from gdp_prefill_flashinfer_chunk.
    conv_pool[0].fill_(5.5)
    save_midchunk_conv_snapshots(raw, conv_pool, slots, resumed, short_plan)
    assert torch.equal(conv_pool[1, :, 0], conv_pool[0, :, 2])
    assert torch.equal(conv_pool[1, :, 1:], raw[0:2].T)
    gdp_prefill_flashinfer_chunk(
        convolved,
        gate,
        beta_raw,
        time_raw,
        neg_exp_a_log,
        dt_bias,
        gdp_norm,
        ssm_pool,
        slots,
        resumed,
        bounds_3x,
        heads=heads,
        g_clamp_value=20.0,
        gdp_eps=1e-6,
        midchunk_plan=short_plan,
    )


# ---------------------------------------------------------------------------
# 3. Exact Mathematical Equivalence: Forced-Chunked vs Mid-Chunked Prefill (CPU + CUDA)
# ---------------------------------------------------------------------------


def _assert_close_metrics(got: torch.Tensor, ref: torch.Tensor, *, label: str, tol: float = 1e-4):
    g = got.float()
    r = ref.float()
    max_abs = float((g - r).abs().max().item())
    l2_rel = float(((g - r).norm() / r.norm().clamp_min(1e-12)).item())
    assert max_abs < tol or l2_rel < tol, (
        f"{label} mismatch: max_abs={max_abs:.3e}, l2_rel={l2_rel:.3e} (tol={tol})"
    )
    assert l2_rel < tol, f"{label} l2_rel={l2_rel:.3e} >= {tol}"


@pytest.mark.cpu_only
@pytest.mark.parametrize("resumed_init", [False, True])
def test_midchunk_4x_forced_vs_1x_full_equivalence_cpu(resumed_init: bool) -> None:
    """Verify 4x forced-chunked prefill == 1x mid-chunked prefill for outputs, SSM & conv snapshots."""
    torch.manual_seed(2026 + int(resumed_init))
    # Use scaled 4x32 = 128 tokens on CPU for fast execution while exercising the exact 4-segment
    # (3 interior snapshots + 1 terminal) math; full 4x1024 = 4096 is covered on CUDA below and
    # in test_midchunk_4x1024_plan_and_conv_cpu.
    seg_len = 32
    total_tokens = 4 * seg_len
    heads, m, dv, dk = 4, 3, 64, 128
    conv_dim = m * heads * (dv + dk) + heads * dk
    conv_kernel = 4
    conv_w = conv_kernel - 1
    g_clamp = 20.0
    gdp_eps = 1e-6

    raw = torch.randn(total_tokens, conv_dim, dtype=torch.bfloat16) * 0.15
    conv_weight = torch.randn(conv_dim, conv_kernel, dtype=torch.bfloat16) * 0.2
    gate = torch.randn(total_tokens, heads * dv, dtype=torch.bfloat16) * 0.4
    beta_raw = torch.randn(total_tokens, m * heads, dtype=torch.bfloat16)
    time_raw = torch.randn(total_tokens, heads, dtype=torch.bfloat16)
    neg_exp_a_log = -(torch.randn(heads, dtype=torch.float32) * 0.3).exp()
    dt_bias = torch.randn(heads, dtype=torch.float32) * 0.1
    gdp_norm = torch.randn(heads * dv, dtype=torch.bfloat16)

    # Strided non-contiguous V2-style pools (stride(0) padded by 2x).
    init_ssm_val = torch.randn(heads, dv, dk, dtype=torch.float32) * 0.1
    init_conv_val = torch.randn(conv_dim, conv_w, dtype=torch.bfloat16) * 0.1

    raw_ssm_forced = torch.full((8, 2, heads, dv, dk), 777.0, dtype=torch.float32)
    raw_conv_forced = torch.full((8, 2, conv_dim, conv_w), 77.0, dtype=torch.bfloat16)
    ssm_forced = raw_ssm_forced[:, 0]
    conv_forced = raw_conv_forced[:, 0]

    raw_ssm_mid = raw_ssm_forced.clone()
    raw_conv_mid = raw_conv_forced.clone()
    ssm_mid = raw_ssm_mid[:, 0]
    conv_mid = raw_conv_mid[:, 0]

    live_slot = 1
    if resumed_init:
        ssm_forced[live_slot].copy_(init_ssm_val)
        conv_forced[live_slot].copy_(init_conv_val)
        ssm_mid[live_slot].copy_(init_ssm_val)
        conv_mid[live_slot].copy_(init_conv_val)

    # --- Reference: 4 forced chunks of `seg_len`, snapshotting SSM & conv after each chunk ---
    forced_outs: list[torch.Tensor] = []
    forced_ssm_snaps: list[torch.Tensor] = []
    forced_conv_snaps: list[torch.Tensor] = []
    for k in range(4):
        lo = k * seg_len
        hi = (k + 1) * seg_len
        is_resumed = resumed_init or (k > 0)
        conv_k = _causal_conv_prefill_ref(
            raw[lo:hi],
            conv_weight,
            conv_forced,
            [0, seg_len],
            [live_slot],
            [is_resumed],
        )
        out_k = gdp_prefill_chunk(
            conv_k,
            gate[lo:hi],
            beta_raw[lo:hi],
            time_raw[lo:hi],
            neg_exp_a_log,
            dt_bias,
            gdp_norm,
            ssm_forced,
            torch.tensor([live_slot], dtype=torch.int32),
            torch.tensor([is_resumed], dtype=torch.bool),
            torch.tensor([0, seg_len * 3], dtype=torch.int32),
            heads=heads,
            g_clamp_value=g_clamp,
            gdp_eps=gdp_eps,
            max_ctx_seqlen_3x=seg_len * 3,
            cu_seqlens_3x_cpu=(0, seg_len * 3),
        )
        forced_outs.append(out_k)
        forced_ssm_snaps.append(ssm_forced[live_slot].clone())
        forced_conv_snaps.append(conv_forced[live_slot].clone())

    ref_mixed = torch.cat(forced_outs, dim=0)

    # --- Candidate: 1 full mid-chunked prefill with 3 interior snapshot slots [3, 5, 6] ---
    snap_slots = [3, 5, 6]
    plan = MidchunkSnapshotPlan.build(
        [
            (0, seg_len, snap_slots[0]),
            (0, 2 * seg_len, snap_slots[1]),
            (0, 3 * seg_len, snap_slots[2]),
        ],
        [total_tokens],
    )
    assert plan is not None
    # Save interior conv snapshots BEFORE causal_conv_prefill overwrites live_slot!
    save_midchunk_conv_snapshots(
        raw,
        conv_mid,
        torch.tensor([live_slot], dtype=torch.int32),
        torch.tensor([resumed_init], dtype=torch.bool),
        plan,
    )
    conv_full = _causal_conv_prefill_ref(
        raw,
        conv_weight,
        conv_mid,
        [0, total_tokens],
        [live_slot],
        [resumed_init],
    )
    got_mixed = gdp_prefill_chunk(
        conv_full,
        gate,
        beta_raw,
        time_raw,
        neg_exp_a_log,
        dt_bias,
        gdp_norm,
        ssm_mid,
        torch.tensor([live_slot], dtype=torch.int32),
        torch.tensor([resumed_init], dtype=torch.bool),
        torch.tensor([0, total_tokens * 3], dtype=torch.int32),
        heads=heads,
        g_clamp_value=g_clamp,
        gdp_eps=gdp_eps,
        max_ctx_seqlen_3x=total_tokens * 3,
        cu_seqlens_3x_cpu=(0, total_tokens * 3),
        midchunk_plan=plan,
    )

    _assert_close_metrics(got_mixed, ref_mixed, label="output_tokens", tol=1e-4)
    for idx, slot in enumerate(snap_slots):
        _assert_close_metrics(
            ssm_mid[slot], forced_ssm_snaps[idx], label=f"interior_ssm[{idx}]", tol=1e-4
        )
        assert torch.equal(conv_mid[slot], forced_conv_snaps[idx]), f"interior_conv[{idx}] mismatch"
    _assert_close_metrics(ssm_mid[live_slot], forced_ssm_snaps[3], label="final_ssm", tol=1e-4)
    assert torch.equal(conv_mid[live_slot], forced_conv_snaps[3])
    # Untouched pool slots and strided neighbor planes must stay pristine.
    assert torch.all(ssm_mid[0] == 777.0)
    assert torch.all(raw_ssm_mid[:, 1] == 777.0)
    assert torch.all(raw_conv_mid[:, 1] == 77.0)


@pytest.mark.cpu_only
def test_midchunk_mixed_length_batch_resumed_and_short_conv_offset_cpu() -> None:
    """Verify mixed-length multi-request batch (0, 2, and 3 interior snapshots; resumed True/False;
    including short off < W=3 conv history carry and snap_slot=-1 skip)."""
    torch.manual_seed(3031)
    # Req 0: len=30, resumed=False, interior snapshots at [2, 16] (tests off=2 < W=3 fresh carry!)
    # Req 1: len=12, resumed=True,  no interior snapshots (tests 0-snapshot sequence in mixed batch!)
    # Req 2: len=45, resumed=True,  interior snapshots at [1, 16, 32] (tests off=1 < W=3 resumed carry!)
    lengths = [30, 12, 45]
    resumed_flags = [False, True, True]
    req_snaps = {
        0: [(2, 4), (16, 5)],
        1: [],
        2: [(1, 6), (16, 7), (32, 8)],
    }
    live_slots = [1, 2, 3]
    total_tokens = sum(lengths)
    starts = [0, 30, 42, 87]

    heads, m, dv, dk = 2, 3, 64, 128
    conv_dim = m * heads * (dv + dk) + heads * dk
    conv_kernel = 4
    conv_w = conv_kernel - 1
    g_clamp = 20.0
    gdp_eps = 1e-6

    raw = torch.randn(total_tokens, conv_dim, dtype=torch.bfloat16) * 0.15
    conv_weight = torch.randn(conv_dim, conv_kernel, dtype=torch.bfloat16) * 0.2
    gate = torch.randn(total_tokens, heads * dv, dtype=torch.bfloat16) * 0.4
    beta_raw = torch.randn(total_tokens, m * heads, dtype=torch.bfloat16)
    time_raw = torch.randn(total_tokens, heads, dtype=torch.bfloat16)
    neg_exp_a_log = -(torch.randn(heads, dtype=torch.float32) * 0.3).exp()
    dt_bias = torch.randn(heads, dtype=torch.float32) * 0.1
    gdp_norm = torch.randn(heads * dv, dtype=torch.bfloat16)

    ssm_mid = torch.full((12, heads, dv, dk), 999.0, dtype=torch.float32)
    conv_mid = torch.full((12, conv_dim, conv_w), 99.0, dtype=torch.bfloat16)
    for r, (slot, flag) in enumerate(zip(live_slots, resumed_flags)):
        if flag:
            ssm_mid[slot] = torch.randn(heads, dv, dk, dtype=torch.float32) * 0.2
            conv_mid[slot] = torch.randn(conv_dim, conv_w, dtype=torch.bfloat16) * 0.2

    ssm_ref = ssm_mid.clone()
    conv_ref = conv_mid.clone()

    # Reference: run each request independently, chunked at its own snapshot points.
    ref_outs: list[torch.Tensor] = []
    ref_snap_ssm: dict[int, torch.Tensor] = {}
    ref_snap_conv: dict[int, torch.Tensor] = {}
    for r, length in enumerate(lengths):
        base = starts[r]
        slot = live_slots[r]
        cuts = [off for off, _ in req_snaps[r]] + [length]
        snap_ids = [s for _, s in req_snaps[r]] + [None]
        prev = 0
        for seg_idx, (cut, snap_id) in enumerate(zip(cuts, snap_ids)):
            lo = base + prev
            hi = base + cut
            seg_len = hi - lo
            is_res = resumed_flags[r] or (seg_idx > 0)
            c_seg = _causal_conv_prefill_ref(
                raw[lo:hi], conv_weight, conv_ref, [0, seg_len], [slot], [is_res]
            )
            o_seg = gdp_prefill_chunk(
                c_seg,
                gate[lo:hi],
                beta_raw[lo:hi],
                time_raw[lo:hi],
                neg_exp_a_log,
                dt_bias,
                gdp_norm,
                ssm_ref,
                torch.tensor([slot], dtype=torch.int32),
                torch.tensor([is_res], dtype=torch.bool),
                torch.tensor([0, seg_len * 3], dtype=torch.int32),
                heads=heads,
                g_clamp_value=g_clamp,
                gdp_eps=gdp_eps,
            )
            ref_outs.append(o_seg)
            if snap_id is not None:
                ref_snap_ssm[snap_id] = ssm_ref[slot].clone()
                ref_snap_conv[snap_id] = conv_ref[slot].clone()
            prev = cut
    ref_mixed = torch.cat(ref_outs, dim=0)

    # Candidate: one batched mid-chunked prefill call across all 3 heterogeneous sequences!
    flat_snaps = [(r, off, slot) for r, items in req_snaps.items() for off, slot in items]
    # Also verify snap_slot < 0 skipping on a separate test below; here all slots are valid.
    plan = MidchunkSnapshotPlan.build(flat_snaps, lengths)
    assert plan is not None
    # Non-contiguous wave check: wave 0 has spans (0,2), (30,42), (42,43) -> non-contiguous!
    assert plan.segments[0].is_contiguous_slice is False
    assert len(plan.segments) == 4  # Req 2 has 4 pieces: [0,1), [1,16), [16,32), [32,45)

    slots_t = torch.tensor(live_slots, dtype=torch.int32)
    resumed_t = torch.tensor(resumed_flags, dtype=torch.bool)
    save_midchunk_conv_snapshots(raw, conv_mid, slots_t, resumed_t, plan)
    conv_full = _causal_conv_prefill_ref(
        raw, conv_weight, conv_mid, starts, live_slots, resumed_flags
    )
    got_mixed = gdp_prefill_chunk(
        conv_full,
        gate,
        beta_raw,
        time_raw,
        neg_exp_a_log,
        dt_bias,
        gdp_norm,
        ssm_mid,
        slots_t,
        resumed_t,
        torch.tensor([s * 3 for s in starts], dtype=torch.int32),
        heads=heads,
        g_clamp_value=g_clamp,
        gdp_eps=gdp_eps,
        midchunk_plan=plan,
    )

    _assert_close_metrics(got_mixed, ref_mixed, label="mixed_batch_output", tol=1e-4)
    for snap_id, expected_ssm in ref_snap_ssm.items():
        _assert_close_metrics(
            ssm_mid[snap_id], expected_ssm, label=f"mixed_snap_ssm[{snap_id}]", tol=1e-4
        )
        assert torch.equal(conv_mid[snap_id], ref_snap_conv[snap_id]), (
            f"mixed_snap_conv[{snap_id}] mismatch"
        )
    for slot in live_slots:
        _assert_close_metrics(
            ssm_mid[slot], ssm_ref[slot], label=f"mixed_live_ssm[{slot}]", tol=1e-4
        )
        assert torch.equal(conv_mid[slot], conv_ref[slot])

    # Verify snap_slot < 0 entries are cleanly skipped without touching any pool slot.
    conv_probe = torch.full((4, conv_dim, conv_w), 42.0, dtype=torch.bfloat16)
    neg_plan = MidchunkSnapshotPlan.build([(0, 4, -1)], [10])
    save_midchunk_conv_snapshots(
        raw[:10],
        conv_probe,
        torch.tensor([1], dtype=torch.int32),
        torch.tensor([False], dtype=torch.bool),
        neg_plan,
    )
    assert torch.all(conv_probe == 42.0)


@pytest.mark.cpu_only
def test_midchunk_4x1024_plan_and_conv_cpu() -> None:
    """Verify 4x1024 = 4096-token plan geometry and 3-token conv snapshot exactness on CPU."""
    torch.manual_seed(4096)
    total_tokens = 4096
    conv_dim = 64
    conv_w = 3
    raw = torch.randn(total_tokens, conv_dim, dtype=torch.bfloat16)
    conv_pool = torch.zeros((10, conv_dim, conv_w), dtype=torch.bfloat16)

    plan = MidchunkSnapshotPlan.build([(0, 1024, 2), (0, 2048, 4), (0, 3072, 7)], [4096])
    assert plan is not None
    assert len(plan.segments) == 4
    assert [seg.token_spans for seg in plan.segments] == [
        ((0, 1024),),
        ((1024, 2048),),
        ((2048, 3072),),
        ((3072, 4096),),
    ]
    assert [seg.cu_seqlens_3x_cpu for seg in plan.segments] == [(0, 3072)] * 4
    assert all(seg.is_contiguous_slice for seg in plan.segments)
    assert [seg.is_interior_snapshot for seg in plan.segments] == [
        (True,),
        (True,),
        (True,),
        (False,),
    ]

    save_midchunk_conv_snapshots(
        raw,
        conv_pool,
        torch.tensor([1], dtype=torch.int32),
        torch.tensor([False], dtype=torch.bool),
        plan,
    )
    for off, slot in ((1024, 2), (2048, 4), (3072, 7)):
        assert torch.equal(conv_pool[slot], raw[off - 3 : off].T)


@pytest.mark.parametrize("resumed_init", [False, True])
def test_cuda_midchunk_4x1024_vs_1x4096_flashinfer_equivalence(resumed_init: bool) -> None:
    """CUDA SM10x parity: 4x1024 forced-chunked vs 1x4096 mid-chunked FlashInfer GDN prefill."""
    device = _require_sm10x_flashinfer()
    torch.manual_seed(7001 + int(resumed_init))

    chunk = 1024
    total_tokens = 4 * chunk
    heads, m, dv, dk = 10, 3, 64, 128
    conv_dim = m * heads * (dv + dk) + heads * dk
    conv_kernel = 4
    conv_w = conv_kernel - 1
    g_clamp = 20.0
    gdp_eps = 1e-6

    raw = torch.randn(total_tokens, conv_dim, dtype=torch.bfloat16, device=device) * 0.15
    conv_weight = torch.randn(conv_dim, conv_kernel, dtype=torch.bfloat16, device=device) * 0.2
    gate = torch.randn(total_tokens, heads * dv, dtype=torch.bfloat16, device=device) * 0.4
    beta_raw = torch.randn(total_tokens, m * heads, dtype=torch.bfloat16, device=device)
    time_raw = torch.randn(total_tokens, heads, dtype=torch.bfloat16, device=device)
    neg_exp_a_log = -(torch.randn(heads, dtype=torch.float32, device=device) * 0.3).exp()
    dt_bias = torch.randn(heads, dtype=torch.float32, device=device) * 0.1
    gdp_norm = torch.randn(heads * dv, dtype=torch.bfloat16, device=device)

    # Strided non-contiguous V2 pools on CUDA to verify int64 pool stride math.
    raw_ssm_forced = torch.zeros((8, 2, heads, dv, dk), dtype=torch.float32, device=device)
    raw_conv_forced = torch.zeros((8, 2, conv_dim, conv_w), dtype=torch.bfloat16, device=device)
    ssm_forced = raw_ssm_forced[:, 0]
    conv_forced = raw_conv_forced[:, 0]
    live_slot = 1
    if resumed_init:
        ssm_forced[live_slot] = torch.randn(heads, dv, dk, dtype=torch.float32, device=device) * 0.1
        conv_forced[live_slot] = (
            torch.randn(conv_dim, conv_w, dtype=torch.bfloat16, device=device) * 0.1
        )
    raw_ssm_mid = raw_ssm_forced.clone()
    raw_conv_mid = raw_conv_forced.clone()
    ssm_mid = raw_ssm_mid[:, 0]
    conv_mid = raw_conv_mid[:, 0]

    # Reference: 4 separate 1,024-token forced chunks.
    forced_outs: list[torch.Tensor] = []
    forced_ssm_snaps: list[torch.Tensor] = []
    forced_conv_snaps: list[torch.Tensor] = []
    for k in range(4):
        lo, hi = k * chunk, (k + 1) * chunk
        is_res = resumed_init or (k > 0)
        conv_k = _causal_conv_prefill_ref(
            raw[lo:hi], conv_weight, conv_forced, [0, chunk], [live_slot], [is_res]
        )
        out_k = gdp_prefill_flashinfer_chunk(
            conv_k,
            gate[lo:hi],
            beta_raw[lo:hi],
            time_raw[lo:hi],
            neg_exp_a_log,
            dt_bias,
            gdp_norm,
            ssm_forced,
            torch.tensor([live_slot], dtype=torch.int32, device=device),
            torch.tensor([is_res], dtype=torch.bool, device=device),
            torch.tensor([0, chunk * 3], dtype=torch.int32, device=device),
            heads=heads,
            g_clamp_value=g_clamp,
            gdp_eps=gdp_eps,
            max_ctx_seqlen_3x=chunk * 3,
            cu_seqlens_3x_cpu=(0, chunk * 3),
        )
        forced_outs.append(out_k)
        forced_ssm_snaps.append(ssm_forced[live_slot].clone())
        forced_conv_snaps.append(conv_forced[live_slot].clone())
    ref_mixed = torch.cat(forced_outs, dim=0)

    # Candidate: 1x4096 mid-chunked prefill capturing snapshots at 1024, 2048, 3072.
    snap_slots = [3, 5, 6]
    plan = MidchunkSnapshotPlan.build(
        [(0, 1024, snap_slots[0]), (0, 2048, snap_slots[1]), (0, 3072, snap_slots[2])],
        [total_tokens],
    )
    slots_t = torch.tensor([live_slot], dtype=torch.int32, device=device)
    resumed_t = torch.tensor([resumed_init], dtype=torch.bool, device=device)
    save_midchunk_conv_snapshots(raw, conv_mid, slots_t, resumed_t, plan)
    conv_full = _causal_conv_prefill_ref(
        raw, conv_weight, conv_mid, [0, total_tokens], [live_slot], [resumed_init]
    )
    got_mixed = gdp_prefill_flashinfer_chunk(
        conv_full,
        gate,
        beta_raw,
        time_raw,
        neg_exp_a_log,
        dt_bias,
        gdp_norm,
        ssm_mid,
        slots_t,
        resumed_t,
        torch.tensor([0, total_tokens * 3], dtype=torch.int32, device=device),
        heads=heads,
        g_clamp_value=g_clamp,
        gdp_eps=gdp_eps,
        max_ctx_seqlen_3x=total_tokens * 3,
        cu_seqlens_3x_cpu=(0, total_tokens * 3),
        midchunk_plan=plan,
    )

    _assert_close_metrics(got_mixed, ref_mixed, label="cuda_4x1024_output", tol=1e-4)
    for idx, slot in enumerate(snap_slots):
        _assert_close_metrics(
            ssm_mid[slot], forced_ssm_snaps[idx], label=f"cuda_interior_ssm[{idx}]", tol=1e-4
        )
        assert torch.equal(conv_mid[slot], forced_conv_snaps[idx])
    _assert_close_metrics(ssm_mid[live_slot], forced_ssm_snaps[3], label="cuda_final_ssm", tol=1e-4)
    assert torch.equal(conv_mid[live_slot], forced_conv_snaps[3])


def test_cuda_midchunk_mixed_batch_flashinfer_equivalence() -> None:
    """CUDA SM10x parity for a mixed-length batch with uneven interior snapshot counts."""
    device = _require_sm10x_flashinfer()
    torch.manual_seed(7099)

    lengths = [2048, 512, 3072]
    resumed_flags = [False, True, True]
    req_snaps = {0: [(1024, 4)], 1: [], 2: [(1024, 5), (2048, 6)]}
    live_slots = [1, 2, 3]
    starts = [0, 2048, 2560, 5632]
    total_tokens = starts[-1]

    heads, m, dv, dk = 10, 3, 64, 128
    conv_dim = m * heads * (dv + dk) + heads * dk
    conv_kernel = 4
    conv_w = conv_kernel - 1
    g_clamp = 20.0
    gdp_eps = 1e-6

    raw = torch.randn(total_tokens, conv_dim, dtype=torch.bfloat16, device=device) * 0.15
    conv_weight = torch.randn(conv_dim, conv_kernel, dtype=torch.bfloat16, device=device) * 0.2
    gate = torch.randn(total_tokens, heads * dv, dtype=torch.bfloat16, device=device) * 0.4
    beta_raw = torch.randn(total_tokens, m * heads, dtype=torch.bfloat16, device=device)
    time_raw = torch.randn(total_tokens, heads, dtype=torch.bfloat16, device=device)
    neg_exp_a_log = -(torch.randn(heads, dtype=torch.float32, device=device) * 0.3).exp()
    dt_bias = torch.randn(heads, dtype=torch.float32, device=device) * 0.1
    gdp_norm = torch.randn(heads * dv, dtype=torch.bfloat16, device=device)

    ssm_mid = torch.zeros((10, heads, dv, dk), dtype=torch.float32, device=device)
    conv_mid = torch.zeros((10, conv_dim, conv_w), dtype=torch.bfloat16, device=device)
    for slot, flag in zip(live_slots, resumed_flags):
        if flag:
            ssm_mid[slot] = torch.randn(heads, dv, dk, dtype=torch.float32, device=device) * 0.1
            conv_mid[slot] = (
                torch.randn(conv_dim, conv_w, dtype=torch.bfloat16, device=device) * 0.1
            )
    ssm_ref = ssm_mid.clone()
    conv_ref = conv_mid.clone()

    ref_outs: list[torch.Tensor] = []
    ref_snap_ssm: dict[int, torch.Tensor] = {}
    ref_snap_conv: dict[int, torch.Tensor] = {}
    for r, length in enumerate(lengths):
        base = starts[r]
        slot = live_slots[r]
        cuts = [off for off, _ in req_snaps[r]] + [length]
        snap_ids = [s for _, s in req_snaps[r]] + [None]
        prev = 0
        for seg_idx, (cut, snap_id) in enumerate(zip(cuts, snap_ids)):
            lo, hi = base + prev, base + cut
            seg_len = hi - lo
            is_res = resumed_flags[r] or (seg_idx > 0)
            c_seg = _causal_conv_prefill_ref(
                raw[lo:hi], conv_weight, conv_ref, [0, seg_len], [slot], [is_res]
            )
            o_seg = gdp_prefill_flashinfer_chunk(
                c_seg,
                gate[lo:hi],
                beta_raw[lo:hi],
                time_raw[lo:hi],
                neg_exp_a_log,
                dt_bias,
                gdp_norm,
                ssm_ref,
                torch.tensor([slot], dtype=torch.int32, device=device),
                torch.tensor([is_res], dtype=torch.bool, device=device),
                torch.tensor([0, seg_len * 3], dtype=torch.int32, device=device),
                heads=heads,
                g_clamp_value=g_clamp,
                gdp_eps=gdp_eps,
                max_ctx_seqlen_3x=seg_len * 3,
                cu_seqlens_3x_cpu=(0, seg_len * 3),
            )
            ref_outs.append(o_seg)
            if snap_id is not None:
                ref_snap_ssm[snap_id] = ssm_ref[slot].clone()
                ref_snap_conv[snap_id] = conv_ref[slot].clone()
            prev = cut
    ref_mixed = torch.cat(ref_outs, dim=0)

    flat_snaps = [(r, off, slot) for r, items in req_snaps.items() for off, slot in items]
    plan = MidchunkSnapshotPlan.build(flat_snaps, lengths)
    slots_t = torch.tensor(live_slots, dtype=torch.int32, device=device)
    resumed_t = torch.tensor(resumed_flags, dtype=torch.bool, device=device)
    save_midchunk_conv_snapshots(raw, conv_mid, slots_t, resumed_t, plan)
    conv_full = _causal_conv_prefill_ref(
        raw, conv_weight, conv_mid, starts, live_slots, resumed_flags
    )
    got_mixed = gdp_prefill_flashinfer_chunk(
        conv_full,
        gate,
        beta_raw,
        time_raw,
        neg_exp_a_log,
        dt_bias,
        gdp_norm,
        ssm_mid,
        slots_t,
        resumed_t,
        torch.tensor([s * 3 for s in starts], dtype=torch.int32, device=device),
        heads=heads,
        g_clamp_value=g_clamp,
        gdp_eps=gdp_eps,
        max_ctx_seqlen_3x=max(lengths) * 3,
        cu_seqlens_3x_cpu=tuple(s * 3 for s in starts),
        midchunk_plan=plan,
    )

    _assert_close_metrics(got_mixed, ref_mixed, label="cuda_mixed_output", tol=1e-4)
    for snap_id, expected_ssm in ref_snap_ssm.items():
        _assert_close_metrics(
            ssm_mid[snap_id], expected_ssm, label=f"cuda_mixed_snap_ssm[{snap_id}]", tol=1e-4
        )
        assert torch.equal(conv_mid[snap_id], ref_snap_conv[snap_id])
    for slot in live_slots:
        _assert_close_metrics(
            ssm_mid[slot], ssm_ref[slot], label=f"cuda_mixed_live_ssm[{slot}]", tol=1e-4
        )
        assert torch.equal(conv_mid[slot], conv_ref[slot])


# ---------------------------------------------------------------------------
# 4. AST Hygiene Checks: Zero Non-Constexpr Triton Globals & Zero Cross-Family Imports (CPU)
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
def test_ast_zero_non_constexpr_globals_in_triton_kernels() -> None:
    """Confirm no @triton.jit kernel in gdp_prefill_chunk.py references non-constexpr module globals."""
    source = _GDP_PREFILL_CHUNK_PATH.read_text()
    tree = ast.parse(source)

    # Collect module-level variable names (excluding imports, classes, functions, tl.constexpr defs).
    module_globals: set[str] = set()
    constexpr_globals: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Assign):
            is_constexpr = (
                isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Attribute)
                and node.value.func.attr == "constexpr"
            )
            for target in node.targets:
                if isinstance(target, ast.Name):
                    if is_constexpr:
                        constexpr_globals.add(target.id)
                    else:
                        module_globals.add(target.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            is_constexpr = (
                isinstance(node.annotation, ast.Attribute) and node.annotation.attr == "constexpr"
            )
            if is_constexpr:
                constexpr_globals.add(node.target.id)
            else:
                module_globals.add(node.target.id)

    def _is_triton_jit(dec: ast.expr) -> bool:
        if isinstance(dec, ast.Attribute) and dec.attr == "jit":
            return True
        if (
            isinstance(dec, ast.Call)
            and isinstance(dec.func, ast.Attribute)
            and dec.func.attr == "jit"
        ):
            return True
        return False

    found_kernels: list[str] = []
    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and any(
            _is_triton_jit(d) for d in node.decorator_list
        ):
            found_kernels.append(node.name)
            params = {arg.arg for arg in node.args.args}
            assigned: set[str] = set()
            loaded: set[str] = set()
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name):
                    if isinstance(sub.ctx, ast.Store):
                        assigned.add(sub.id)
                    elif isinstance(sub.ctx, ast.Load):
                        loaded.add(sub.id)
            leaked = sorted((loaded - params - assigned) & (module_globals - constexpr_globals))
            if leaked:
                violations.append(f"{node.name} references non-constexpr module globals: {leaked}")

    assert "_save_midchunk_conv_snapshots_kernel" in found_kernels
    assert len(found_kernels) >= 5
    assert not violations, "\n".join(violations)


@pytest.mark.cpu_only
def test_ast_zero_scalar_param_to_int64_in_triton_kernels() -> None:
    """Confirm no @triton.jit kernel in gdp_prefill_chunk.py calls `.to(...)` on any scalar kernel
    parameter (Triton 3.9 specializes int==1 scalar arguments like strides as Python int constexprs,
    where `<param>.to(tl.int64)` raises AttributeError: 'int' object has no attribute 'to')."""
    source = _GDP_PREFILL_CHUNK_PATH.read_text()
    tree = ast.parse(source)

    def _is_triton_jit(dec: ast.expr) -> bool:
        if isinstance(dec, ast.Attribute) and dec.attr == "jit":
            return True
        if (
            isinstance(dec, ast.Call)
            and isinstance(dec.func, ast.Attribute)
            and dec.func.attr == "jit"
        ):
            return True
        return False

    found_kernels: list[str] = []
    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and any(
            _is_triton_jit(d) for d in node.decorator_list
        ):
            found_kernels.append(node.name)
            params = {arg.arg for arg in node.args.args}
            for sub in ast.walk(node):
                if (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Attribute)
                    and sub.func.attr == "to"
                    and isinstance(sub.func.value, ast.Name)
                    and sub.func.value.id in params
                ):
                    violations.append(
                        f"{node.name}:{sub.lineno} calls {sub.func.value.id}.to(...) on kernel parameter"
                    )

    assert len(found_kernels) >= 5
    assert not violations, "\n".join(violations)


@pytest.mark.cpu_only
def test_triton_sm103_aot_compile_all_gdp_prefill_kernels() -> None:
    """AOT-compile every @triton.jit kernel in gdp_prefill_chunk.py for SM103 with Triton's real
    CUDABackend binder (catches Triton 3.9 int==1 constexpr specialization bugs like stride.to())."""
    triton = pytest.importorskip("triton")
    from triton.backends.compiler import GPUTarget
    from triton.backends.nvidia.compiler import CUDABackend
    from triton.runtime.jit import create_function_from_signature

    target = GPUTarget("cuda", 103, 32)
    backend = CUDABackend(target)

    def _compile_with_binder(kernel_name: str, kwargs: dict[str, Any]) -> None:
        kernel = getattr(sm103_gdp, kernel_name)
        binder = create_function_from_signature(kernel.signature, kernel.params, backend)
        _bound, sig_and_spec, _target_kw = binder(**kwargs)
        signature = {p.name: s[0] for p, s in zip(kernel.params, sig_and_spec)}
        constexprs = {
            p.name: s[1] for p, s in zip(kernel.params, sig_and_spec) if s[0] == "constexpr"
        }
        src = triton.compiler.ASTSource(fn=kernel, signature=signature, constexprs=constexprs)
        compiled = triton.compile(src, target=target)
        assert "ptx" in compiled.asm and len(compiled.asm["ptx"]) > 0

    bf16 = torch.empty(1, dtype=torch.bfloat16)
    fp32 = torch.empty(1, dtype=torch.float32)
    i32 = torch.empty(1, dtype=torch.int32)
    b1 = torch.empty(1, dtype=torch.bool)

    _compile_with_binder(
        "_save_midchunk_conv_snapshots_kernel",
        dict(
            raw_ptr=bf16,
            conv_pool_ptr=bf16,
            req_idx_ptr=i32,
            seq_start_ptr=i32,
            local_off_ptr=i32,
            snap_slot_ptr=i32,
            live_slot_ptr=i32,
            resumed_ptr=b1,
            stride_rt=28160,
            stride_rc=1,
            stride_ps=168960,
            stride_pc=3,
            stride_pw=1,
            C=28160,
            W=3,
            BLOCK_C=256,
        ),
    )
    _compile_with_binder(
        "_gather_carried_states_pad128_kernel",
        dict(
            pool_ptr=fp32,
            dst_ptr=fp32,
            slot_ptr=i32,
            resumed_ptr=b1,
            stride_ps=655360,
            stride_ph=8192,
            stride_pv=128,
            stride_pk=1,
            H=40,
            DV=64,
            DK=128,
            PAD_V=128,
            BLOCK=4096,
        ),
    )
    _compile_with_binder(
        "_scatter_final_states_unpad64_kernel",
        dict(
            src_ptr=fp32,
            pool_ptr=fp32,
            slot_ptr=i32,
            stride_ps=655360,
            stride_ph=8192,
            stride_pv=128,
            stride_pk=1,
            H=40,
            DV=64,
            DK=128,
            PAD_V=128,
            BLOCK=4096,
        ),
    )
    _compile_with_binder(
        "_gdp_prefill_pack_qkvgb_pad128_kernel",
        dict(
            conv_ptr=bf16,
            beta_ptr=bf16,
            time_ptr=bf16,
            neg_exp_a_log_ptr=fp32,
            dt_bias_ptr=fp32,
            q_out_ptr=bf16,
            k_out_ptr=bf16,
            v_out_ptr=bf16,
            alpha_out_ptr=fp32,
            beta_out_ptr=fp32,
            stride_ct=28160,
            stride_bt=120,
            stride_tt=40,
            g_clamp_value=20.0,
            H=40,
        ),
    )
    _compile_with_binder(
        "_gdp_post_gate_rmsnorm_kernel",
        dict(
            out_ptr=bf16,
            gate_ptr=bf16,
            norm_w_ptr=bf16,
            mixed_ptr=bf16,
            stride_ot=15360,
            stride_oh=128,
            stride_gt=2560,
            stride_mt=2560,
            substep_offset=1,
            eps=1e-6,
            H=40,
            DV=64,
            BLOCK_V=64,
        ),
    )


@pytest.mark.cpu_only
def test_gdn_per_seq_use_cp_multi_request_short_chunk_wave() -> None:
    """Verify multi-seq ``[1024, 512, 1024]`` wave selects ``use_cp=False`` via per-seq ``max_seqlen // 3``.

    Regression test for live GB300 Run ``b29bb815``: passing summed ``total_tokens=2560`` instead of
    per-sequence ``max_seqlen // 3 = 1024`` falsely triggered FlashInfer's slower CP kernel on
    multi-request short-chunk TEP4 batches (``H=10 <= 16``) and caused the mixed-batch
    FlashInfer equivalence check to cross CP vs non-CP reduction orders.
    """
    seen: list[dict[str, Any]] = []

    def _spy_gdn(**kwargs: Any) -> None:
        seen.append({"use_cp": kwargs["use_cp"], "max_seqlen": kwargs["max_seqlen"]})

    # Wave 0 of lengths=[2048, 512, 3072] with 1024-token snapshots -> [1024, 512, 1024] (sum=2560).
    lengths = [1024, 512, 1024]
    total_tokens = sum(lengths)
    heads = 10  # TEP4
    q = torch.empty((3 * total_tokens, heads, 128), dtype=torch.bfloat16)
    a = torch.empty((3 * total_tokens, heads), dtype=torch.float32)
    st = torch.empty((len(lengths), heads, 128, 128), dtype=torch.float32)
    cu_cpu = (0, 3 * 1024, 3 * 1536, 3 * 2560)
    cu = torch.tensor(cu_cpu, dtype=torch.int32)
    _invoke_gdn_chunk_backend(
        q=q,
        k=q,
        v=q,
        alpha=a,
        beta=a,
        initial_state=st,
        cu_seqlens=cu,
        output=q,
        output_state=st,
        max_seqlen=3 * max(lengths),
        cu_seqlens_cpu=cu_cpu,
        gdn_fn=_spy_gdn,
    )
    assert seen[-1]["use_cp"] is False
    assert seen[-1]["max_seqlen"] == 3072

    # Single long sequence [4096] (max_seqlen=12288 -> seq_tokens=4096 > 2048) MUST still select "auto".
    long_toks = 4096
    q_long = torch.empty((3 * long_toks, heads, 128), dtype=torch.bfloat16)
    a_long = torch.empty((3 * long_toks, heads), dtype=torch.float32)
    st_long = torch.empty((1, heads, 128, 128), dtype=torch.float32)
    cu_long = torch.tensor([0, 3 * long_toks], dtype=torch.int32)
    _invoke_gdn_chunk_backend(
        q=q_long,
        k=q_long,
        v=q_long,
        alpha=a_long,
        beta=a_long,
        initial_state=st_long,
        cu_seqlens=cu_long,
        output=q_long,
        output_state=st_long,
        max_seqlen=3 * long_toks,
        cu_seqlens_cpu=(0, 3 * long_toks),
        gdn_fn=_spy_gdn,
    )
    assert seen[-1]["use_cp"] == "auto"

    # DEP (H=40 > 16) keeps "auto" even for short multi-seq waves.
    q_dep = torch.empty((3 * total_tokens, 40, 128), dtype=torch.bfloat16)
    a_dep = torch.empty((3 * total_tokens, 40), dtype=torch.float32)
    st_dep = torch.empty((len(lengths), 40, 128, 128), dtype=torch.float32)
    _invoke_gdn_chunk_backend(
        q=q_dep,
        k=q_dep,
        v=q_dep,
        alpha=a_dep,
        beta=a_dep,
        initial_state=st_dep,
        cu_seqlens=cu,
        output=q_dep,
        output_state=st_dep,
        max_seqlen=3 * max(lengths),
        cu_seqlens_cpu=cu_cpu,
        gdn_fn=_spy_gdn,
    )
    assert seen[-1]["use_cp"] == "auto"


@pytest.mark.parametrize("heads", [10, 5], ids=["tep4_h10", "tep8_h5"])
def test_cuda_midchunk_odd_lengths_tep4_tep8_flashinfer_alignment_equivalence(heads: int) -> None:
    """CUDA SM10x regression test for odd-length TEP4 (H=10) & TEP8 (H=5) multi-request batches.

    Reproduces live GB300 Run ``0581395d`` (GSM8K c=32 crash on TEP4 ``H=10``) with
    odd-length batches ``[65, 129, 2051]`` and ``[65, 129]``, forcing odd
    ``contiguous_tok_lo`` slices on Waves 1+ into FlashInfer ``chunk_gated_delta_rule_sm100``.
    """
    device = _require_sm10x_flashinfer()
    torch.manual_seed(9200 + heads)

    m, dv, dk = 3, 64, 128
    conv_dim = m * heads * (dv + dk) + heads * dk
    conv_kernel = 4
    conv_w = conv_kernel - 1
    g_clamp = 20.0
    gdp_eps = 1e-6

    for lengths, req_snaps, live_slots, resumed_flags in (
        ([65, 129], {0: [], 1: [(64, 4)]}, [1, 2], [False, True]),
        (
            [65, 129, 2051],
            {0: [], 1: [(64, 4)], 2: [(1024, 5), (2048, 6)]},
            [1, 2, 3],
            [False, True, False],
        ),
    ):
        starts = [0]
        for ln in lengths:
            starts.append(starts[-1] + ln)
        total_tokens = starts[-1]

        raw = torch.randn(total_tokens, conv_dim, dtype=torch.bfloat16, device=device) * 0.15
        conv_weight = torch.randn(conv_dim, conv_kernel, dtype=torch.bfloat16, device=device) * 0.2
        gate = torch.randn(total_tokens, heads * dv, dtype=torch.bfloat16, device=device) * 0.4
        beta_raw = torch.randn(total_tokens, m * heads, dtype=torch.bfloat16, device=device)
        time_raw = torch.randn(total_tokens, heads, dtype=torch.bfloat16, device=device)
        neg_exp_a_log = -(torch.randn(heads, dtype=torch.float32, device=device) * 0.3).exp()
        dt_bias = torch.randn(heads, dtype=torch.float32, device=device) * 0.1
        gdp_norm = torch.randn(heads * dv, dtype=torch.bfloat16, device=device)

        ssm_mid = torch.zeros((10, heads, dv, dk), dtype=torch.float32, device=device)
        conv_mid = torch.zeros((10, conv_dim, conv_w), dtype=torch.bfloat16, device=device)
        for slot, flag in zip(live_slots, resumed_flags):
            if flag:
                ssm_mid[slot] = torch.randn(heads, dv, dk, dtype=torch.float32, device=device) * 0.1
                conv_mid[slot] = (
                    torch.randn(conv_dim, conv_w, dtype=torch.bfloat16, device=device) * 0.1
                )
        ssm_ref = ssm_mid.clone()
        conv_ref = conv_mid.clone()

        ref_outs: list[torch.Tensor] = []
        ref_snap_ssm: dict[int, torch.Tensor] = {}
        ref_snap_conv: dict[int, torch.Tensor] = {}
        for r, length in enumerate(lengths):
            base = starts[r]
            slot = live_slots[r]
            cuts = [off for off, _ in req_snaps[r]] + [length]
            snap_ids = [s for _, s in req_snaps[r]] + [None]
            prev = 0
            for seg_idx, (cut, snap_id) in enumerate(zip(cuts, snap_ids)):
                lo, hi = base + prev, base + cut
                seg_len = hi - lo
                is_res = resumed_flags[r] or (seg_idx > 0)
                c_seg = _causal_conv_prefill_ref(
                    raw[lo:hi], conv_weight, conv_ref, [0, seg_len], [slot], [is_res]
                )
                o_seg = gdp_prefill_flashinfer_chunk(
                    c_seg,
                    gate[lo:hi],
                    beta_raw[lo:hi],
                    time_raw[lo:hi],
                    neg_exp_a_log,
                    dt_bias,
                    gdp_norm,
                    ssm_ref,
                    torch.tensor([slot], dtype=torch.int32, device=device),
                    torch.tensor([is_res], dtype=torch.bool, device=device),
                    torch.tensor([0, seg_len * 3], dtype=torch.int32, device=device),
                    heads=heads,
                    g_clamp_value=g_clamp,
                    gdp_eps=gdp_eps,
                    max_ctx_seqlen_3x=seg_len * 3,
                    cu_seqlens_3x_cpu=(0, seg_len * 3),
                )
                ref_outs.append(o_seg)
                if snap_id is not None:
                    ref_snap_ssm[snap_id] = ssm_ref[slot].clone()
                    ref_snap_conv[snap_id] = conv_ref[slot].clone()
                prev = cut
        ref_mixed = torch.cat(ref_outs, dim=0)

        flat_snaps = [(r, off, slot) for r, items in req_snaps.items() for off, slot in items]
        plan = MidchunkSnapshotPlan.build(flat_snaps, lengths)
        slots_t = torch.tensor(live_slots, dtype=torch.int32, device=device)
        resumed_t = torch.tensor(resumed_flags, dtype=torch.bool, device=device)
        save_midchunk_conv_snapshots(raw, conv_mid, slots_t, resumed_t, plan)
        conv_full = _causal_conv_prefill_ref(
            raw, conv_weight, conv_mid, starts, live_slots, resumed_flags
        )
        got_mixed = gdp_prefill_flashinfer_chunk(
            conv_full,
            gate,
            beta_raw,
            time_raw,
            neg_exp_a_log,
            dt_bias,
            gdp_norm,
            ssm_mid,
            slots_t,
            resumed_t,
            torch.tensor([s * 3 for s in starts], dtype=torch.int32, device=device),
            heads=heads,
            g_clamp_value=g_clamp,
            gdp_eps=gdp_eps,
            max_ctx_seqlen_3x=max(lengths) * 3,
            cu_seqlens_3x_cpu=tuple(s * 3 for s in starts),
            midchunk_plan=plan,
        )

        _assert_close_metrics(got_mixed, ref_mixed, label=f"cuda_odd_h{heads}_output", tol=1e-4)
        for snap_id, expected_ssm in ref_snap_ssm.items():
            _assert_close_metrics(
                ssm_mid[snap_id],
                expected_ssm,
                label=f"cuda_odd_h{heads}_snap_ssm[{snap_id}]",
                tol=1e-4,
            )
            assert torch.equal(conv_mid[snap_id], ref_snap_conv[snap_id])
        for slot in live_slots:
            _assert_close_metrics(
                ssm_mid[slot], ssm_ref[slot], label=f"cuda_odd_h{heads}_live_ssm[{slot}]", tol=1e-4
            )
            assert torch.equal(conv_mid[slot], conv_ref[slot])


@pytest.mark.cpu_only
def test_zero_cross_family_imports_in_midchunk_files() -> None:
    """Confirm sm103_common/cache_manager.py and gdp_prefill_chunk.py never import sibling families."""
    for path in (_CACHE_MANAGER_PATH, _GDP_PREFILL_CHUNK_PATH):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "kimi_k31" not in alias.name, f"{path} imports {alias.name}"
                    assert "kimi_k3" not in alias.name, f"{path} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert "kimi_k31" not in mod, f"{path} imports from {mod}"
                assert "kimi_k3" not in mod, f"{path} imports from {mod}"
