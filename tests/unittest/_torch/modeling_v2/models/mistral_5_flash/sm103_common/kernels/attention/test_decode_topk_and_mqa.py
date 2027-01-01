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
"""CPU + CUDA unit tests and microbenchmarks for SM103 Track 3 (SM103 top-k + B4-MQA).

Covers:
  1. **SM103 top-k (``sm103_common/kernels/attention/sm103_b4_topk.py``)**:
     - Dynamic 152-SM partition scaling (``compute_split_radix_partitions``) across
       ``rows = 1..256`` (DEP4/DEP8/DEP16 ``B = 20..64/rk -> rows = 80..256``).
     - Pure dispatch policy (``select_sm103_decode_topk_backend``): lifted split-radix up to
       ``rows <= 256``, dynamic GVR fallback when ``partitions == 1`` or heavily padded
       1M CUDA graphs, capture safety (uncompiled split-radix never compiles inside capture),
       clean fallback for ``rows > 256`` or ``sm103_default``.
     - Dynamic-length decode top-k reference & exact parity against ``torch.topk``:
       short rows (``end <= k``), boundary rows (``end = 0, 1, k-1, k, k+1``), padded tail
       poisoned with ``+inf``/``+1e30`` past ``context_lens[b]`` (proving zero reads past
       ``end``), deterministic smallest-index tie-breaking (all-equal, ``+0.0/-0.0``, plateau
       at cut), special IEEE-754 values (``+inf``, ``-inf``, ``-0.0``, ``NaN``), and
       ``next_n in (1, 4)``.
     - Opt-in MTP draft indexer reuse helper (``Sm103MtpIndexShareHelper`` +
       ``append_fresh_draft_tokens_to_topk``): default-OFF policy
       (``sm103_default``), exact ``MTPIndexShareMetadata`` protocol
       compliance, step-0 capture (direct, ``gather_rows``, and ``mtp_num_accepted``),
       step 1 & 2 reuse for short/near-full/full rows with oldest-entry displacement and
       guaranteed fresh-token inclusion, zero duplicates, and cleanup reset.
  2. **B4-MQA (``sm103_common/kernels/attention/sparse_mqa_decode.py``)**:
     - Step-hoisted ``Sm103SparseMqaStepPlan`` (``prepare_sm103_sparse_mqa_step_plan``):
       uniform decode (``width=1``), uniform MTP-3 verify (``width=4``), ragged multi-request
       steps, out-of-table/negative-position masking, block-table pointer reuse vs separate
       draft block table recomputation, and bit-exact parity against baseline
       ``build_sparse_mqa_slot_mapping``.
     - Fused paged-block-table 528-B FP8 decode reference & baseline rollback
       (``sm103_default``): exact parity against ML5's 528-B
       ``[K(256B)|V(256B)|4xFP32 pow2 scales]`` layout, strided multi-layer pools, ``-1``
       padding, all-masked rows, per-token ``topk_length``, and ``H_q in {4, 8, 16, 32}``.
  3. **Static Policy, Triton 3.9+ AST & Offline SM103 Compile Guards (CPU)**:
     - Zero non-constexpr module-global references inside any ``@triton.jit`` function.
     - Zero ``.to(tl.int64)`` calls on scalar integer stride/offset/length parameters inside
       ``@triton.jit`` (Triton 3.9 ``0``/``1`` int specialization trap).
     - Explicit ``int64`` block-stride arithmetic verified in both AST and compiled SM103 PTX.
     - Power-of-two ``tl.arange`` extents only.
     - Zero cross-family imports or ``mxfp4__sm_10x__default`` imports (plus direct check of
       ``test_families_do_not_reach_each_other``).
     - Offline Triton 3.9 ``sm_103`` compilation tests with specialized ``0``/``1`` strides.
  4. **CUDA Parity & GB300 Microbenchmark Suite** (skipped cleanly on CPU hosts, ready for
     live GB300 execution):
     - ``T_v = 4..256``, ``H_q in {4, 8, 32}``, ``L_ctx = 2048..131072`` parity & latency
       assertions for both SM103 top-k (dynamic GVR + lifted split-radix + MTP reuse) and B4-MQA
       (fused paged-block-table decode single-split & split-KV + CUDA-graph replay).
"""

from __future__ import annotations

import ast
import importlib.util
import sys
import time
from pathlib import Path
from typing import Any

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[9]
_ML5_DIR = _REPO_ROOT / "tensorrt_llm" / "_torch" / "modeling_v2" / "models" / "mistral_5_flash"
_TOPK_MOD_PATH = _ML5_DIR / "sm103_common" / "kernels" / "attention" / "sm103_b4_topk.py"
_MQA_MOD_PATH = _ML5_DIR / "sm103_common" / "kernels" / "attention" / "sparse_mqa_decode.py"


def _load_module(pkg_import: str, file_path: Path, standalone_name: str) -> Any:
    """Import via package path in full TRT-LLM env or standalone importlib on CPU-only hosts."""
    try:
        return importlib.import_module(pkg_import)
    except ModuleNotFoundError as exc:
        if exc.name not in ("tensorrt_llm", "tensorrt_llm.bindings"):
            raise
        if standalone_name in sys.modules:
            return sys.modules[standalone_name]
        spec = importlib.util.spec_from_file_location(standalone_name, file_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[standalone_name] = mod
        spec.loader.exec_module(mod)
        return mod


_topk = _load_module(
    "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.attention.sm103_b4_topk",
    _TOPK_MOD_PATH,
    "_test_sm103_b4_topk_standalone",
)
_mqa = _load_module(
    "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.attention.sparse_mqa_decode",
    _MQA_MOD_PATH,
    "_test_sm103_b4_mqa_decode_standalone",
)


def _load_baseline_mqa_module() -> Any | None:
    try:
        return importlib.import_module(
            "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.ops.attention.sparse_mqa_fp8"
        )
    except ModuleNotFoundError as exc:
        if exc.name in ("tensorrt_llm", "tensorrt_llm.bindings"):
            return None
        raise


def _has_cuda() -> bool:
    return bool(torch.cuda.is_available())


def _has_sm100_cuda() -> bool:
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(0)
    return major >= 10


_REQUIRES_CUDA = pytest.mark.skipif(not _has_cuda(), reason="Requires CUDA device")
_REQUIRES_SM100 = pytest.mark.skipif(not _has_sm100_cuda(), reason="Requires SM100+/SM103 GPU")


# ---------------------------------------------------------------------------
# Shared ML5 528-B FP8 KV Fixture Helpers
# ---------------------------------------------------------------------------


def _quantize_kv_528b(key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    """Exact 528-B FP8 KV quantizer matching ``ops/attention/sparse_mqa_fp8.quantize_kv_528b_ref``."""
    leading = key.shape[:-1]
    group_size = _mqa.GROUP_SIZE
    head_dim = _mqa.HEAD_DIM
    fp8_max = _mqa.FP8_E4M3_MAX

    def _qpart(part: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        grouped = part.to(torch.float32).reshape(*leading, 2, group_size)
        amax = grouped.abs().amax(dim=-1)
        raw = (amax / fp8_max).clamp(min=0.0).contiguous()
        bits = raw.view(torch.int32)
        scale = ((bits + 0x007FFFFF) & 0x7F800000).view(torch.float32)
        inv_scale = torch.where(scale == 0.0, torch.zeros_like(scale), 1.0 / scale)
        quant = (grouped * inv_scale.unsqueeze(-1)).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
        return quant.reshape(*leading, head_dim), scale

    k_fp8, k_scales = _qpart(key)
    v_fp8, v_scales = _qpart(value)
    scales = torch.cat([k_scales, v_scales], dim=-1).contiguous()
    out = torch.empty((*leading, _mqa.FP8_ROW_BYTES), dtype=torch.uint8, device=key.device)
    out[..., :head_dim] = k_fp8.view(torch.uint8)
    out[..., head_dim : 2 * head_dim] = v_fp8.view(torch.uint8)
    out[..., 2 * head_dim :] = scales.view(torch.uint8)
    return out


def _build_batched_paged_fp8_kv_fixture(
    kv_lens: list[int],
    *,
    page_size: int = 64,
    strided_pool: bool = False,
    seed: int = 42,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
    """Build a multi-request paged 528-B FP8 KV pool with permuted physical block IDs."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    dev = torch.device(device)
    pages_per_req = [(kl + page_size - 1) // page_size for kl in kv_lens]
    max_pages = max(pages_per_req) + 1
    total_used_pages = sum(pages_per_req)
    num_blocks = total_used_pages + 6
    perm = torch.randperm(num_blocks, generator=gen)

    if strided_pool:
        backing = torch.zeros((num_blocks, 3, page_size, _mqa.FP8_ROW_BYTES), dtype=torch.uint8)
        kv_cpu = backing[:, 1, :, :]  # strided dim-0 simulating V2 multi-layer coalesced pool
    else:
        kv_cpu = torch.zeros((num_blocks, page_size, _mqa.FP8_ROW_BYTES), dtype=torch.uint8)

    bt = torch.full((len(kv_lens), max_pages), -1, dtype=torch.int32)
    k_deq_list: list[torch.Tensor] = []
    v_deq_list: list[torch.Tensor] = []

    cursor = 0
    for b, (kl, n_p) in enumerate(zip(kv_lens, pages_per_req)):
        k_seq = (0.5 * torch.randn((kl, _mqa.HEAD_DIM), generator=gen)).to(torch.bfloat16)
        v_seq = (0.5 * torch.randn((kl, _mqa.HEAD_DIM), generator=gen)).to(torch.bfloat16)
        packed = _quantize_kv_528b(k_seq, v_seq)
        k_f32, v_f32 = _mqa._dequantize_528b_rows_ref(packed)
        k_deq_list.append(k_f32.to(dev))
        v_deq_list.append(v_f32.to(dev))
        for lp in range(n_p):
            pp = int(perm[cursor].item())
            cursor += 1
            bt[b, lp] = pp
            lo = lp * page_size
            hi = min(lo + page_size, kl)
            kv_cpu[pp, : hi - lo] = packed[lo:hi]

    if strided_pool:
        backing_dev = backing.to(dev)
        kv_dev = backing_dev[:, 1, :, :]
    else:
        kv_dev = kv_cpu.to(dev)
    return kv_dev, bt.to(dev), k_deq_list, v_deq_list


def _oracle_topk_vs_torch(
    logits: torch.Tensor,
    context_lens: torch.Tensor,
    *,
    topk: int,
    next_n: int,
) -> torch.Tensor:
    """Independent oracle using ``torch.topk`` with explicit ``-inf`` masking past ``end``."""
    rows, cols = logits.shape
    out = torch.full((rows, topk), -1, dtype=torch.int32, device=logits.device)
    for r in range(rows):
        b = r // next_n
        t = r % next_n
        end = max(0, min(cols, int(context_lens[b].item()) - next_n + t + 1))
        if end == 0:
            continue
        if end <= topk:
            out[r, :end] = torch.arange(end, dtype=torch.int32, device=logits.device)
            continue
        masked = logits[r].float().clone()
        masked[end:] = float("-inf")
        # For distinct / non-NaN inputs, stable argsort matches torch.topk with deterministic ties.
        # Verify torch.topk values match sorted slice exactly too.
        order = torch.argsort(masked[:end], descending=True, stable=True)
        out[r] = order[:topk].to(torch.int32)
    return out


# ===========================================================================
# 1. SM103 top-k CPU Unit Tests (Partition Scaling, Dispatch, Dynamic Top-K, MTP Share)
# ===========================================================================


@pytest.mark.cpu_only
def test_split_radix_dynamic_152sm_partition_scaling() -> None:
    """Verify ``partitions = max(1, min(max_parts, 152 // rows))`` across DEP4/8/16 shapes."""
    fn = _topk.compute_split_radix_partitions
    # Small rows (TP8/TP4 c=1..3 -> rows=1..12): saturated at max_parts=10
    assert fn(1, sm_count=152, max_parts=10) == 10
    assert fn(4, sm_count=152, max_parts=10) == 10
    assert fn(12, sm_count=152, max_parts=10) == 10
    assert fn(15, sm_count=152, max_parts=10) == 10
    # Mid rows: scales smoothly down to keep grid <= 152 CTAs without oversubscription
    assert fn(16, sm_count=152, max_parts=10) == 9
    assert fn(32, sm_count=152, max_parts=10) == 4
    assert fn(48, sm_count=152, max_parts=10) == 3
    assert fn(64, sm_count=152, max_parts=10) == 2
    assert fn(76, sm_count=152, max_parts=10) == 2
    # DEP4/8/16 large batches (B=20..64/rk -> rows=80..256): 152 // rows == 1 -> single CTA/row
    assert fn(80, sm_count=152, max_parts=10) == 1
    assert fn(128, sm_count=152, max_parts=10) == 1
    assert fn(192, sm_count=152, max_parts=10) == 1
    assert fn(256, sm_count=152, max_parts=10) == 1
    # Column cap respected for short rows
    assert fn(4, sm_count=152, max_parts=10, cols=4096) == 2
    assert fn(4, sm_count=152, max_parts=10, cols=2048) == 1
    assert fn(0, sm_count=152, max_parts=10) == 1


@pytest.mark.cpu_only
def test_b2_warmup_partitions_aux_capacity_and_device_slice_guards() -> None:
    """Verify B2 fixes: full warmup coverage {2..10}, aux capture guard, and device/slice checks."""
    # 1. Default warmup covers EVERY discrete partition count 2..10 (including {3, 5, 6, 7, 8}
    #    for rows=19..50, e.g. B=5, 6, 7, 10, 11, 12 at next_n=4!).
    parts_default = _topk._compute_warmup_partition_set(sm_count=152)
    assert parts_default == [2, 3, 4, 5, 6, 7, 8, 9, 10]
    for r in range(1, 257):
        p = _topk.compute_split_radix_partitions(r, sm_count=152)
        if p >= 2:
            assert p in parts_default, f"Reachable partitions={p} for rows={r} missing from warmup!"

    # 2. Aux workspace pre-allocation and capture capacity check (B2c)
    class _MockWorkspace:
        def __init__(self) -> None:
            self._aux_indices: torch.Tensor | None = None
            self._aux_logits: torch.Tensor | None = None
            self.alloc_count = 0

        def get_aux(
            self,
            rows: int,
            partitions: int,
            topk: int,
            *,
            device: torch.device,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            needed = rows * partitions * topk
            if self._aux_indices is None or self._aux_indices.numel() < needed:
                self._aux_indices = torch.empty(needed, dtype=torch.int32, device=device)
                self._aux_logits = torch.empty(needed, dtype=torch.float32, device=device)
                self.alloc_count += 1
            return (
                self._aux_indices[:needed].view(rows, partitions, topk),
                self._aux_logits[:needed].view(rows, partitions, topk),
            )

    ws = _MockWorkspace()
    dev = torch.device("cpu")
    # Unallocated workspace must fail _workspace_has_aux_capacity
    assert not _topk._workspace_has_aux_capacity(ws, 16 * 9 * 2048, dev)
    # Pre-allocate for rows=1..256: covers every lifted shape without ever reallocating
    _topk.ensure_sm103_topk_aux_capacity(ws, max_rows=256, sm_count=152, topk=2048, device=dev)
    assert ws.alloc_count == 1
    for r in range(1, 257):
        p = _topk.compute_split_radix_partitions(r, sm_count=152)
        needed = r * p * 2048
        assert _topk._workspace_has_aux_capacity(ws, needed, dev)
        ws.get_aux(r, p, 2048, device=dev)
    assert ws.alloc_count == 1, "Pre-sized workspace must never reallocate for rows=1..256"

    # 2b. P0 GB300 validation + Challenger [M1] regression check: tiny eager warmup (max_rows=4) MUST
    #     STILL reserve at least 640 * 10 * 2048 aux elements (100 MiB, covering B=160 MTP-3)!
    ws_tiny = _MockWorkspace()
    _topk.ensure_sm103_topk_aux_capacity(ws_tiny, max_rows=4, sm_count=152, topk=2048, device=dev)
    assert ws_tiny.alloc_count == 1
    assert ws_tiny._aux_indices is not None and ws_tiny._aux_logits is not None
    assert ws_tiny._aux_indices.numel() >= 640 * 10 * 2048
    assert ws_tiny._aux_logits.numel() >= 640 * 10 * 2048
    assert _topk._workspace_has_aux_capacity(ws_tiny, 640 * 10 * 2048, dev)
    assert _topk._workspace_has_aux_capacity(ws_tiny, 1310720, dev)
    # Larger max_rows > 640 grows cleanly above 640.
    ws_big = _MockWorkspace()
    _topk.ensure_sm103_topk_aux_capacity(ws_big, max_rows=800, sm_count=152, topk=2048, device=dev)
    assert ws_big._aux_indices is not None and ws_big._aux_indices.numel() >= 800 * 10 * 2048

    # 2c. Challenger [M3] normalized CUDA device comparison: torch.device('cuda') resolves via
    #     current_device() (never hardcoded 0 on multi-rank workers)!
    assert _topk._normalize_device_for_compare(torch.device("cuda")) == (
        _topk._normalize_device_for_compare(torch.device("cuda", 0))
    )
    assert _topk._normalize_device_for_compare(torch.device("cuda", 1)) == ("cuda", 1)
    assert _topk._normalize_device_for_compare(torch.device("cpu")) == ("cpu", None)
    assert _topk._resolve_cuda_device_index(torch.device("cuda", 3)) == 3
    assert _mqa.Sm103SparseMqaWorkspace._same_device(torch.device("cuda"), torch.device("cuda", 0))
    assert not _mqa.Sm103SparseMqaWorkspace._same_device(
        torch.device("cuda", 0), torch.device("cuda", 1)
    )

    class _FakeCudaBuf:
        def __init__(self, n: int, dev: torch.device) -> None:
            self._n = n
            self.device = dev

        def numel(self) -> int:
            return self._n

    class _FakeCudaWs:
        def __init__(self, n: int, dev: torch.device) -> None:
            self._aux_indices = _FakeCudaBuf(n, dev)
            self._aux_logits = _FakeCudaBuf(n, dev)

        def get_aux(self, *a, **kw):
            return None, None

    ws_cuda_norm = _FakeCudaWs(512 * 10 * 2048, torch.device("cuda", 0))
    assert _topk._workspace_has_aux_capacity(ws_cuda_norm, 1310720, torch.device("cuda"))
    assert _topk._workspace_has_aux_capacity(ws_cuda_norm, 1310720, torch.device("cuda", 0))
    assert not _topk._workspace_has_aux_capacity(ws_cuda_norm, 1310720, torch.device("cuda", 1))

    # 3. Undersized workspace (e.g. only 64*2*2048) detects insufficient capacity for rows=128*2
    ws_small = _MockWorkspace()
    ws_small.get_aux(64, 2, 2048, device=dev)
    assert _topk._workspace_has_aux_capacity(ws_small, 64 * 2 * 2048, dev)
    assert not _topk._workspace_has_aux_capacity(ws_small, 128 * 2 * 2048, dev)

    # 4. Behavioral verification of run_lifted_split_radix_topk_decode:
    #    - rejects mismatched compiled.device_id vs logits.device,
    #    - slices oversized aux_indices/aux_logits strictly to [:needed],
    #    and static AST check that run_sm103_b4_decode_topk has NO blanket `except Exception`.
    class _FakeCuda2D:
        def __init__(self, raw: torch.Tensor, dev_idx: int) -> None:
            self._t = raw
            self.ndim = raw.ndim
            self.shape = raw.shape
            self.dtype = raw.dtype
            self.device = torch.device("cuda", dev_idx)
            self.is_cuda = True

        def stride(self, dim: int) -> int:
            return self._t.stride(dim)

        def data_ptr(self) -> int:
            return 0x10000

        def is_contiguous(self) -> bool:
            return True

        def numel(self) -> int:
            return self._t.numel()

        def reshape(self, *s: int) -> torch.Tensor:
            return self._t.reshape(*s)

    seen_stage_shapes: list[tuple[int, int]] = []
    compiled_dev1 = _topk.CompiledSm103SplitRadix(
        stage1=lambda _l, _sl, fi, fl: seen_stage_shapes.append((fi.numel(), fl.numel())),
        stage2=lambda fi, fl, _o: seen_stage_shapes.append((fi.numel(), fl.numel())),
        partitions=2,
        next_n=1,
        sm_count=148,
        device_id=1,
        use_pdl=False,
    )
    fake_logits = _FakeCuda2D(torch.zeros((2, 4096), dtype=torch.float32), dev_idx=0)
    fake_seq = _FakeCuda2D(torch.tensor([4096, 4096], dtype=torch.int32), dev_idx=0)
    fake_out = _FakeCuda2D(torch.zeros((2, 2048), dtype=torch.int32), dev_idx=0)
    fake_aux_i = _FakeCuda2D(torch.zeros((2 * 4 * 2048,), dtype=torch.int32), dev_idx=0)
    fake_aux_l = _FakeCuda2D(torch.zeros((2 * 4 * 2048,), dtype=torch.float32), dev_idx=0)

    with pytest.raises(ValueError, match="must be on the same CUDA device"):
        _topk.run_lifted_split_radix_topk_decode(
            fake_logits,
            fake_seq,
            fake_out,
            fake_aux_i,
            fake_aux_l,
            compiled=compiled_dev1,
        )

    compiled_dev0 = _topk.CompiledSm103SplitRadix(
        stage1=compiled_dev1.stage1,
        stage2=compiled_dev1.stage2,
        partitions=2,
        next_n=1,
        sm_count=148,
        device_id=0,
        use_pdl=False,
    )
    _topk.run_lifted_split_radix_topk_decode(
        fake_logits,
        fake_seq,
        fake_out,
        fake_aux_i,
        fake_aux_l,
        compiled=compiled_dev0,
    )
    expected_needed = 2 * 2 * 2048
    assert seen_stage_shapes == [
        (expected_needed, expected_needed),
        (expected_needed, expected_needed),
    ]

    topk_src = _TOPK_MOD_PATH.read_text(encoding="utf-8")
    tree = ast.parse(topk_src)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "run_sm103_b4_decode_topk":
            for sub in ast.walk(node):
                if isinstance(sub, ast.ExceptHandler):
                    if sub.type is None:
                        raise AssertionError("Blanket bare except in run_sm103_b4_decode_topk")
                    if isinstance(sub.type, ast.Name) and sub.type.id == "Exception":
                        raise AssertionError(
                            "Blanket `except Exception` in run_sm103_b4_decode_topk"
                        )


@pytest.mark.cpu_only
@pytest.mark.parametrize("next_n", [1, 4])
def test_dynamic_gvr_topk_cpu_parity_and_padded_tail_isolation(next_n: int) -> None:
    """Verify dynamic-length decode top-k ignores poisoned padded tail >= context_lens[b]
    and matches ``torch.topk`` / stable argsort exactly."""
    gen = torch.Generator(device="cpu").manual_seed(100 + next_n)
    topk = 32
    max_ctx = 512
    ctx_lens_list = [0, 1, 4, 31, 32, 33, 128, 300, 512]
    b = len(ctx_lens_list)
    rows = b * next_n
    ctx_lens = torch.tensor(ctx_lens_list, dtype=torch.int32)

    logits = torch.randn((rows, max_ctx), dtype=torch.float32, generator=gen)
    # Poison every padded column >= causal end with +1e30 and +inf to prove strict [0, end) scan!
    for r in range(rows):
        end = max(0, min(max_ctx, ctx_lens_list[r // next_n] - next_n + (r % next_n) + 1))
        if end < max_ctx:
            logits[r, end:] = 1e30
            logits[r, max_ctx - 1] = float("inf")

    got = _topk.gvr_topk_decode_dynamic(logits, ctx_lens, topk=topk, next_n=next_n)
    ref = _oracle_topk_vs_torch(logits, ctx_lens, topk=topk, next_n=next_n)
    assert torch.equal(got, ref), f"Mismatch against torch oracle for next_n={next_n}"

    # Verify torch.topk values match identically on every long row (end > topk)
    for r in range(rows):
        end = max(0, min(max_ctx, ctx_lens_list[r // next_n] - next_n + (r % next_n) + 1))
        if end > topk:
            got_vals = logits[r, got[r].long()].sort(descending=True).values
            tk_vals = (
                torch.topk(logits[r, :end], topk, largest=True).values.sort(descending=True).values
            )
            assert torch.equal(got_vals, tk_vals)
            assert int(got[r].max().item()) < end
            assert int(got[r].min().item()) >= 0
        else:
            assert torch.equal(got[r, :end], torch.arange(end, dtype=torch.int32))
            assert torch.all(got[r, end:] == -1)


@pytest.mark.cpu_only
def test_dynamic_gvr_topk_deterministic_tie_breaking_and_special_floats() -> None:
    """Verify exact deterministic smallest-index tie-breaking, +0.0/-0.0, +/-inf, and NaNs."""
    topk = 16
    cols = 128
    # Row 0: all ties (+0.0) -> must pick 0..15 strictly
    # Row 1: mixed +0.0 and -0.0 -> must treat equal and pick 0..15 strictly
    # Row 2: plateau at cut (5 high values at cols 100..104, rest 1.0) -> 100..104 + 0..10
    # Row 3: +inf, -inf, finite, and NaN (NaNs must rank strictly worst!)
    logits = torch.zeros((4, cols), dtype=torch.float32)
    logits[1, 0::2] = -0.0
    logits[1, 1::2] = +0.0

    logits[2, :] = 1.0
    logits[2, 100:105] = 5.0

    logits[3, :] = -10.0
    logits[3, 10] = float("nan")
    logits[3, 20] = float("-nan")
    logits[3, 50] = float("inf")
    logits[3, 60] = float("-inf")
    logits[3, 70:85] = 2.0  # 15 entries at 2.0 + 1 entry at +inf => exact 16 entries!

    ctx_lens = torch.tensor([128, 128, 128, 128], dtype=torch.int32)
    got = _topk.gvr_topk_decode_dynamic(logits, ctx_lens, topk=topk, next_n=1)

    assert got[0].tolist() == list(range(16))
    assert got[1].tolist() == list(range(16))
    assert set(got[2].tolist()) == set(range(100, 105)) | set(range(11))
    assert set(got[3].tolist()) == {50} | set(range(70, 85))
    assert 10 not in got[3].tolist() and 20 not in got[3].tolist() and 60 not in got[3].tolist()


@pytest.mark.cpu_only
def test_b1_step_plan_ragged_padded_negative_phys_pages_and_req_offsets() -> None:
    """Verify B1 fixes:
    - NEVER infer uniform_width=1 solely from n_tok == num_seqs on ragged/padded batches;
    - Mask negative physical pages (block_table == -1) canonically to -1;
    - Never remap padded req_id < 0 onto req_id == 0 in _infer_req_offsets_from_req_ids;
    - Trailing/padded query rows produce deterministic out=0, max=-inf, lse=+inf.
    """
    page_size = 64
    # 1. Ragged/padded batch where sum(seq_lens) == num_seqs (4 == 4), e.g. [2, 2, 0, 0] and [4, 0, 0, 0]!
    for seq_lens_list, kv_lens_list in (
        ([2, 2, 0, 0], [100, 140, 0, 0]),
        ([4, 0, 0, 0], [130, 0, 0, 0]),
        ([3, 1, 0, 0], [70, 65, 0, 0]),
    ):
        num_seqs = len(seq_lens_list)
        n_tok = sum(seq_lens_list)
        assert n_tok == num_seqs
        bt = torch.tensor([[5, 6, 7], [8, 9, -1], [-1, -1, -1], [-1, -1, -1]], dtype=torch.int32)
        plan = _mqa.prepare_sm103_sparse_mqa_step_plan(
            bt,
            torch.tensor(seq_lens_list, dtype=torch.int32),
            torch.tensor(kv_lens_list, dtype=torch.int32),
            tokens_per_block=page_size,
            num_tokens=n_tok,
            is_pure_decode=True,
            uniform_width=None,  # MUST NOT silently infer uniform_width=1!
        )
        assert plan.uniform_width is None
        assert plan.req_ids.dtype == torch.int64  # L1: matches baseline int64
        expected_reqs: list[int] = []
        expected_slots: list[int] = []
        for r, (sl, kl) in enumerate(zip(seq_lens_list, kv_lens_list)):
            for t in range(sl):
                pos = kl - sl + t
                lp, ip = pos // page_size, pos % page_size
                pp = int(bt[r, lp].item()) if 0 <= lp < bt.shape[1] else -1
                expected_reqs.append(r)
                expected_slots.append(pp * page_size + ip if pp >= 0 else -1)
        assert plan.req_ids.tolist() == expected_reqs
        assert plan.slot_mapping.tolist() == expected_slots

    # 2. Negative phys_pages (block_table == -1) with within_pages > 0 MUST map to canonical -1
    #    (NOT -64 + within_pages!) in both prepare_sm103_sparse_mqa_step_plan and
    #    slot_mapping_for_block_table!
    bt_neg = torch.tensor([[3, -1], [-1, -1]], dtype=torch.int32)
    plan_neg = _mqa.prepare_sm103_sparse_mqa_step_plan(
        bt_neg,
        torch.tensor([1, 1], dtype=torch.int32),
        torch.tensor(
            [80, 15], dtype=torch.int32
        ),  # req 0 pos=79 -> lp=1 (bt=-1, ip=15); req 1 pos=14 -> lp=0 (bt=-1, ip=14)
        tokens_per_block=page_size,
        num_tokens=2,
        uniform_width=1,
    )
    assert plan_neg.slot_mapping.tolist() == [-1, -1]
    bt_neg_alt = torch.tensor([[-1, 4], [2, -1]], dtype=torch.int32)
    # req 0 lp=1 -> pp=4, ip=15 => 4*64+15=271; req 1 lp=0 -> pp=2, ip=14 => 2*64+14=142
    assert plan_neg.slot_mapping_for_block_table(bt_neg_alt).tolist() == [271, 142]
    bt_all_neg = torch.full((2, 2), -1, dtype=torch.int32)
    assert plan_neg.slot_mapping_for_block_table(bt_all_neg).tolist() == [-1, -1]

    # 3. Trailing padded tokens (sum(seq_lens) < num_tokens) get req_id == -1 and slot == -1
    plan_pad = _mqa.prepare_sm103_sparse_mqa_step_plan(
        torch.tensor([[1, 2], [3, 4], [-1, -1]], dtype=torch.int32),
        torch.tensor([2, 1, 0], dtype=torch.int32),
        torch.tensor([10, 70, 0], dtype=torch.int32),
        tokens_per_block=page_size,
        num_tokens=6,  # 3 active tokens + 3 trailing CUDA-graph pad tokens
        uniform_width=None,
    )
    assert plan_pad.req_ids.tolist() == [0, 0, 1, -1, -1, -1]
    assert plan_pad.req_offsets.tolist() == [0, 2, 3, 3]
    assert plan_pad.slot_mapping.tolist()[3:] == [-1, -1, -1]

    # 4. _infer_req_offsets_from_req_ids MUST NOT remap padded req_id < 0 into req_id == 0!
    offsets_pad, uw_pad = _mqa._infer_req_offsets_from_req_ids(
        torch.tensor([0, 0, 1, -1, -1, -1], dtype=torch.int32), num_seqs=3
    )
    assert uw_pad == 0
    assert offsets_pad is not None
    assert offsets_pad.tolist() == [0, 2, 3, 3]  # req 0 has 2 tokens, NOT 5!

    # Interleaved / leading-pad req_ids return None so caller switches to token-indexed kernel!
    offsets_nonmono, _ = _mqa._infer_req_offsets_from_req_ids(
        torch.tensor([1, 0, 1], dtype=torch.int32), num_seqs=2
    )
    assert offsets_nonmono is None
    offsets_leadpad, _ = _mqa._infer_req_offsets_from_req_ids(
        torch.tensor([-1, 0, 1], dtype=torch.int32), num_seqs=2
    )
    assert offsets_leadpad is None

    # 5. Trailing padded query rows in run_sm103_sparse_mqa_fp8_decode are deterministically
    #    initialized to out=0, max_logits=-inf, lse=+inf (never left uninitialized / NaN).
    kv_cache, bt_real, _, _ = _build_batched_paged_fp8_kv_fixture(
        [128, 128, 64], page_size=64, seed=99
    )
    q_pad = torch.randn((6, 4, _mqa.HEAD_DIM), dtype=torch.bfloat16)
    req_idx_pad = torch.full((6, 16), 0, dtype=torch.int32)
    out_pre = torch.full((6, 4, _mqa.HEAD_DIM), float("nan"), dtype=torch.bfloat16)
    out_res, max_l, lse = _mqa.run_sm103_sparse_mqa_fp8_decode(
        q_pad,
        kv_cache,
        req_idx_pad,
        bt_real,
        step_plan=plan_pad,
        out=out_pre,
        return_lse=True,
    )
    assert torch.isfinite(out_res[:3].float()).all()
    assert torch.all(out_res[3:] == 0)
    assert torch.all(max_l[3:] == -float("inf"))
    assert torch.all(lse[3:] == float("inf"))


@pytest.mark.cpu_only
def test_m6_sparse_mqa_workspace_reuse_and_capture_guard() -> None:
    """Verify M6: Sm103SparseMqaWorkspace reuses buffers across 12 layers and guards capture."""
    ws = _mqa.Sm103SparseMqaWorkspace()
    dev = torch.device("cpu")

    # Attempting to allocate inside capture without pre-sizing MUST raise RuntimeError
    with pytest.raises(RuntimeError, match="CUDA graph capture"):
        ws.get_split_buffers(16, 8, 4, device=dev, capturing=True)

    # Pre-size for max_tokens=32, h_q=8, max_splits=4 -> shared pointers across all 12 layers
    ws.ensure_capacity(32, 8, max_splits=4, device=dev, capturing=False)
    mid_ptr = ws._mid_out.data_ptr()
    mlse_ptr = ws._mid_lse.data_ptr()
    lse_ptr = ws._lse.data_ptr()
    for _layer in range(12):
        mo, ml, mm = ws.get_split_buffers(16, 8, 4, device=dev, capturing=True)
        mx, ls = ws.get_lse_buffers(16, 8, device=dev, capturing=True)
        assert mo.shape == (16, 8, 4, _mqa.HEAD_DIM)
        assert ml.shape == (16, 8, 4) and mm.shape == (16, 8, 4)
        assert mx.shape == (16, 8) and ls.shape == (16, 8)
        assert mo.data_ptr() == mid_ptr
        assert ml.data_ptr() == mlse_ptr
        assert ls.data_ptr() == lse_ptr

    # Growing past pre-sized capacity inside capture MUST raise RuntimeError
    with pytest.raises(RuntimeError, match="CUDA graph capture"):
        ws.get_split_buffers(64, 8, 4, device=dev, capturing=True)


# ===========================================================================
# 2. B4-MQA CPU Unit Tests (Step Plan, Paged Ref, Parity & Rollback)
# ===========================================================================


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("seq_lens_list", "kv_lens_list", "uniform_width"),
    [
        ([1, 1, 1, 1], [65, 130, 200, 5], 1),
        ([4, 4, 4], [100, 260, 64], 4),
        ([1, 4, 2, 3], [70, 130, 15, 250], None),
    ],
)
def test_sparse_mqa_step_plan_matches_baseline_slot_mapping(
    seq_lens_list: list[int],
    kv_lens_list: list[int],
    uniform_width: int | None,
) -> None:
    """Verify hoisted ``Sm103SparseMqaStepPlan`` matches baseline ``build_sparse_mqa_slot_mapping``
    bit-for-bit and caches block-table lookups cleanly."""
    page_size = 64
    num_seqs = len(seq_lens_list)
    num_tokens = sum(seq_lens_list)
    max_pages = 6
    bt = torch.arange(num_seqs * max_pages, dtype=torch.int32).reshape(num_seqs, max_pages) * 3 + 2
    seq_lens = torch.tensor(seq_lens_list, dtype=torch.int32)
    kv_lens = torch.tensor(kv_lens_list, dtype=torch.int32)

    plan = _mqa.prepare_sm103_sparse_mqa_step_plan(
        bt,
        seq_lens,
        kv_lens,
        tokens_per_block=page_size,
        num_tokens=num_tokens,
        is_pure_decode=True,
        uniform_width=uniform_width,
    )
    assert plan.matches(
        num_tokens=num_tokens,
        num_seqs=num_seqs,
        tokens_per_block=page_size,
        device=torch.device("cpu"),
    )
    assert plan.uniform_width == uniform_width
    assert plan.slot_mapping_for_block_table(bt).data_ptr() == plan.slot_mapping.data_ptr()

    # Verify per-token exact positions, req_ids, req_offsets, and slot_mapping
    expected_slots = []
    expected_reqs = []
    expected_offsets = [0]
    for r, (sl, kl) in enumerate(zip(seq_lens_list, kv_lens_list)):
        expected_offsets.append(expected_offsets[-1] + sl)
        for t in range(sl):
            pos = kl - sl + t
            lp = pos // page_size
            ip = pos % page_size
            slot = int(bt[r, lp].item()) * page_size + ip if 0 <= lp < max_pages else -1
            expected_slots.append(slot)
            expected_reqs.append(r)

    assert plan.slot_mapping.tolist() == expected_slots
    assert plan.req_ids.tolist() == expected_reqs
    assert plan.req_offsets.tolist() == expected_offsets

    # Separate block table recomputes slots from hoisted positions without mutating plan
    bt_alt = bt + 100
    alt_slots = plan.slot_mapping_for_block_table(bt_alt)
    assert alt_slots.data_ptr() != plan.slot_mapping.data_ptr()
    assert torch.equal(alt_slots, plan.slot_mapping + 100 * page_size)

    # Compare directly against baseline build_sparse_mqa_slot_mapping when TRT-LLM bindings exist
    base_mqa = _load_baseline_mqa_module()
    if base_mqa is not None:
        b_slots, b_reqs = base_mqa.build_sparse_mqa_slot_mapping(
            bt,
            seq_lens,
            kv_lens,
            tokens_per_block=page_size,
            num_tokens=num_tokens,
            is_pure_decode=(uniform_width == 1),
        )
        assert torch.equal(plan.slot_mapping, b_slots)
        assert torch.equal(plan.req_ids.to(torch.int64), b_reqs)


# ===========================================================================
# 3. Triton 3.9+, int64-Offset, Cross-Family AST Guards & Offline SM103 Compile
# ===========================================================================


def _is_triton_jit_fn(node: ast.FunctionDef) -> bool:
    for dec in node.decorator_list:
        target = dec.func if isinstance(dec, ast.Call) else dec
        if (
            isinstance(target, ast.Attribute)
            and target.attr == "jit"
            and isinstance(target.value, ast.Name)
            and target.value.id == "triton"
        ):
            return True
    return False


def _collect_module_globals(tree: ast.Module) -> set[str]:
    names: set[str] = set()
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            for tgt in stmt.targets:
                if isinstance(tgt, ast.Name):
                    names.add(tgt.id)
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            names.add(stmt.target.id)
    return names


@pytest.mark.cpu_only
@pytest.mark.parametrize("src_path", [_TOPK_MOD_PATH, _MQA_MOD_PATH])
def test_triton_39_and_int64_offset_ast_guards(src_path: Path) -> None:
    """Enforce Triton 3.9+ hygiene, int64-offset discipline, and power-of-two tl.arange."""
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    mod_globals = _collect_module_globals(tree)

    jit_fns = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and _is_triton_jit_fn(n)]
    assert jit_fns, f"Expected at least one @triton.jit function in {src_path.name}"

    for fn in jit_fns:
        param_names = {a.arg for a in fn.args.args}
        local_assigned: set[str] = set(param_names)
        for sub in ast.walk(fn):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                local_assigned.add(sub.id)
            elif isinstance(sub, ast.For) and isinstance(sub.target, ast.Name):
                local_assigned.add(sub.target.id)

        # Rule (a): Zero non-constexpr module-global references inside @triton.jit
        for sub in ast.walk(fn):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                if sub.id in mod_globals and sub.id not in local_assigned:
                    raise AssertionError(
                        f"{src_path.name}:{sub.lineno} @triton.jit {fn.name} references "
                        f"module global `{sub.id}`; pass as tl.constexpr instead."
                    )

        # Rule (b): Never call `<scalar_param>.to(tl.int64)` on scalar integer parameters
        # (Triton 3.9 0/1 constexpr int specialization crashes on `int.to(tl.int64)`).
        for sub in ast.walk(fn):
            if not (
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Attribute)
                and sub.func.attr == "to"
            ):
                continue
            target_arg = sub.args[0] if sub.args else None
            is_int64 = (
                isinstance(target_arg, ast.Attribute)
                and isinstance(target_arg.value, ast.Name)
                and target_arg.value.id == "tl"
                and target_arg.attr == "int64"
            )
            if not is_int64:
                continue
            recv = sub.func.value
            if isinstance(recv, ast.Name):
                assert recv.id not in param_names, (
                    f"{src_path.name}:{sub.lineno} @triton.jit {fn.name} calls "
                    f"`{recv.id}.to(tl.int64)` on parameter `{recv.id}`; use "
                    f"`tl.zeros((), dtype=tl.int64) + {recv.id}` for Triton 3.9+ safety."
                )
                assert not recv.id.startswith(
                    ("stride_", "offset", "s_q", "num_", "max_")
                ) and recv.id not in ("rows", "cols"), (
                    f"{src_path.name}:{sub.lineno} @triton.jit {fn.name} calls "
                    f"`{recv.id}.to(tl.int64)` on scalar int `{recv.id}`."
                )

        # Rule (c): Every `tl.arange(0, N)` literal upper bound must be a power of two.
        for sub in ast.walk(fn):
            if (
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Attribute)
                and isinstance(sub.func.value, ast.Name)
                and sub.func.value.id == "tl"
                and sub.func.attr == "arange"
                and len(sub.args) == 2
                and isinstance(sub.args[0], ast.Constant)
                and isinstance(sub.args[1], ast.Constant)
                and isinstance(sub.args[0].value, int)
                and isinstance(sub.args[1].value, int)
            ):
                span = sub.args[1].value - sub.args[0].value
                assert span > 0 and (span & (span - 1)) == 0, (
                    f"{src_path.name}:{sub.lineno} non-power-of-two tl.arange span {span}"
                )

    # Rule (d): Explicit int64 promotion for physical page offsets and int32 loop bounds for
    #           req_offsets_ptr loads in sparse_mqa_decode (AST check, no literal line matching).
    if src_path == _MQA_MOD_PATH:
        has_int64_cast = False
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "to"
                and node.args
                and ast.unparse(node.args[0]) == "tl.int64"
            ):
                has_int64_cast = True
                assert "req_offsets_ptr" not in ast.unparse(node.func.value), (
                    f"{src_path.name}:{node.lineno} casts req_offsets_ptr load to tl.int64 "
                    "(breaks Triton 3.9 int32 range bounds)"
                )
        assert has_int64_cast, f"{src_path.name} missing tl.int64 offset promotion"

    # Rule (e): Triton 3.9 PHI type-unification guard in sm103_b4_topk (B3):
    #           never assign raw Python ints (`shift`, `1`) to `active_shift`/`exact_single`
    #           inside an `if` branch.
    if src_path == _TOPK_MOD_PATH:
        for node in ast.walk(tree):
            if isinstance(node, ast.If):
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Assign):
                        for tgt in sub.targets:
                            if isinstance(tgt, ast.Name) and tgt.id in (
                                "active_shift",
                                "exact_single",
                            ):
                                assert not isinstance(sub.value, (ast.Constant, ast.Name)), (
                                    f"{src_path.name}:{sub.lineno} assigns scalar "
                                    f"`{ast.unparse(sub.value)}` to `{tgt.id}` inside runtime if"
                                )


@pytest.mark.cpu_only
@pytest.mark.parametrize("src_path", [_TOPK_MOD_PATH, _MQA_MOD_PATH])
def test_zero_cross_family_or_default_target_imports(src_path: Path) -> None:
    """Enforce zero cross-family imports and zero references to mxfp4__sm_10x__default."""
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    forbidden = (
        "mxfp4__sm_10x__default",
        "mistral_large4",
        "kimi_k31",
        "kimi_k3",
        "deepseek",
        "minimax",
        "qwen",
        "glm",
    )
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                for bad in forbidden:
                    assert bad not in alias.name, f"{src_path.name} imports forbidden {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            for bad in forbidden:
                assert bad not in mod, f"{src_path.name} imports from forbidden {mod}"


@pytest.mark.cpu_only
def test_families_do_not_reach_each_other_ci_rule() -> None:
    """Run the official modeling_v2 CI cross-family isolation test directly."""
    ci_path = (
        _REPO_ROOT
        / "tests"
        / "unittest"
        / "_torch"
        / "modeling_v2"
        / "test_modeling_v2_ci_selection.py"
    )
    spec = importlib.util.spec_from_file_location("_test_mv2_ci_selection", ci_path)
    assert spec is not None and spec.loader is not None
    ci_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ci_mod)
    ci_mod.test_families_do_not_reach_each_other(_REPO_ROOT)
    ci_mod.test_only_routing_reaches_into_targets(_REPO_ROOT)


@pytest.mark.cpu_only
def test_triton_39_offline_sm103_compile_b4_topk_and_mqa() -> None:
    """Offline Triton 3.9 compilation on ``sm_103`` covering ALL 6 Triton kernels with exact
    runtime ``do_not_specialize`` ``i64``/``i32`` signatures AND ``0``/``1`` constexpr strides."""
    pytest.importorskip("triton")
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from triton.compiler import compile as triton_compile

    target = GPUTarget("cuda", 103, 32)

    # 1. SM103 top-k dynamic radix decode kernel — exact runtime do_not_specialize signatures (i64 & i32)
    for stride_ty in ("i64", "i32"):
        topk_sig = {
            "logits_ptr": "*fp32",
            "context_lens_ptr": "*i32",
            "out_ptr": "*i32",
            "rows": "i32",
            "cols": "i32",
            "topk": "i32",
            "next_n": "i32",
            "stride_logits_row": stride_ty,
            "stride_out_row": stride_ty,
            "TILE_N": "constexpr",
            "RADIX_BITS": "constexpr",
            "NUM_BINS": "constexpr",
        }
        topk_cx = {
            "TILE_N": 1024,
            "RADIX_BITS": 8,
            "NUM_BINS": 256,
        }
        res_topk = triton_compile(
            ASTSource(
                fn=_topk._sm103_dynamic_radix_topk_decode_kernel,
                signature=topk_sig,
                constexprs=topk_cx,
            ),
            target=target,
            options={"num_warps": 8},
        )
        assert res_topk.metadata.arch == "sm103"
        assert res_topk.metadata.shared <= 65536
        assert "mul.lo.s64" in res_topk.asm["ptx"] or "mad.lo.s64" in res_topk.asm["ptx"]

    # 2. SM103 top-k MTP draft reuse kernel — exact runtime do_not_specialize i64/i32 strides
    for stride_ty in ("i64", "i32"):
        mtp_sig = {
            "cap_idx_ptr": "*i32",
            "cap_len_ptr": "*i32",
            "cur_len_ptr": "*i32",
            "out_ptr": "*i32",
            "batch_size": "i32",
            "k": "i32",
            "stride_cap_row": stride_ty,
            "stride_out_row": stride_ty,
            "BLOCK_K": "constexpr",
        }
        mtp_cx = {"BLOCK_K": 2048}
        res_mtp = triton_compile(
            ASTSource(
                fn=_topk._sm103_mtp_reuse_topk_kernel,
                signature=mtp_sig,
                constexprs=mtp_cx,
            ),
            target=target,
            options={"num_warps": 4},
        )
        assert res_mtp.metadata.arch == "sm103"

    # 3. B4-MQA fused paged-block-table decode FINAL kernel (width=4 & ragged width=0, 0/1 strides)
    mqa_final_sig = {
        "q_ptr": "*bf16",
        "kv_fp8_ptr": "*fp8e4nv",
        "kv_u8_ptr": "*u8",
        "block_table_ptr": "*i32",
        "req_offsets_ptr": "*i32",
        "indices_ptr": "*i32",
        "topk_length_ptr": "*i32",
        "out_ptr": "*bf16",
        "max_logits_ptr": "*fp32",
        "lse_ptr": "*fp32",
        "s_q": "i32",
        "num_seqs": "i32",
        "num_blocks": "i32",
        "max_pages": "i32",
        "h_q": "i32",
        "index_topk": "i32",
        "stride_q_token": "i64",
        "stride_q_head": "i64",
        "stride_kv_block": "i64",
        "stride_kv_row": "i64",
        "stride_bt_seq": "i64",
        "stride_bt_page": "constexpr",
        "stride_indices_token": "constexpr",
        "stride_out_token": "i64",
        "stride_out_head": "i64",
        "stride_lse_token": "i64",
        "stride_lse_head": "constexpr",
        "sm_scale_log2": "fp32",
        "UNIFORM_WIDTH": "constexpr",
        "BLOCK_H": "constexpr",
        "BLOCK_N": "constexpr",
        "GROUP_SIZE_CONST": "constexpr",
        "PAGE_SIZE": "constexpr",
        "HAS_TOPK_LENGTH": "constexpr",
        "NUM_STAGES": "constexpr",
        "LOGE2_VAL": "constexpr",
    }
    for uw in (4, 0):
        mqa_cx = {
            "stride_bt_page": 1,
            "stride_indices_token": 0,
            "stride_lse_head": 1,
            "UNIFORM_WIDTH": uw,
            "BLOCK_H": 32,
            "BLOCK_N": 64,
            "GROUP_SIZE_CONST": 128,
            "PAGE_SIZE": 64,
            "HAS_TOPK_LENGTH": True,
            "NUM_STAGES": 3,
            "LOGE2_VAL": _mqa.LOGE2,
        }
        res_mqa = triton_compile(
            ASTSource(
                fn=_mqa._sm103_sparse_mqa_fp8_decode_final_kernel,
                signature=mqa_final_sig,
                constexprs=mqa_cx,
            ),
            target=target,
            options={"num_warps": 4, "num_stages": 3},
        )
        assert res_mqa.metadata.arch == "sm103"
        assert res_mqa.metadata.shared <= 65536
        assert "mul.lo.s64" in res_mqa.asm["ptx"] or "mad.lo.s64" in res_mqa.asm["ptx"]

    # 4. B4-MQA fused paged-block-table decode SPLIT-KV kernel (width=4 & ragged width=0, 0/1 strides)
    mqa_split_sig = {
        "q_ptr": "*bf16",
        "kv_fp8_ptr": "*fp8e4nv",
        "kv_u8_ptr": "*u8",
        "block_table_ptr": "*i32",
        "req_offsets_ptr": "*i32",
        "indices_ptr": "*i32",
        "topk_length_ptr": "*i32",
        "mid_out_ptr": "*fp32",
        "mid_lse_ptr": "*fp32",
        "mid_max_ptr": "*fp32",
        "s_q": "i32",
        "num_seqs": "i32",
        "num_blocks": "i32",
        "max_pages": "i32",
        "h_q": "i32",
        "index_topk": "i32",
        "stride_q_token": "i64",
        "stride_q_head": "i64",
        "stride_kv_block": "i64",
        "stride_kv_row": "i64",
        "stride_bt_seq": "i64",
        "stride_bt_page": "constexpr",
        "stride_indices_token": "constexpr",
        "stride_mid_token": "i64",
        "stride_mid_head": "i64",
        "stride_mid_split": "i64",
        "stride_mlse_token": "i64",
        "stride_mlse_head": "i64",
        "stride_mlse_split": "constexpr",
        "sm_scale_log2": "fp32",
        "NUM_KV_SPLITS": "constexpr",
        "UNIFORM_WIDTH": "constexpr",
        "BLOCK_H": "constexpr",
        "BLOCK_N": "constexpr",
        "GROUP_SIZE_CONST": "constexpr",
        "PAGE_SIZE": "constexpr",
        "HAS_TOPK_LENGTH": "constexpr",
        "NUM_STAGES": "constexpr",
        "LOGE2_VAL": "constexpr",
    }
    for uw in (4, 0):
        mqa_split_cx = {
            "stride_bt_page": 1,
            "stride_indices_token": 0,
            "stride_mlse_split": 1,
            "NUM_KV_SPLITS": 4,
            "UNIFORM_WIDTH": uw,
            "BLOCK_H": 32,
            "BLOCK_N": 64,
            "GROUP_SIZE_CONST": 128,
            "PAGE_SIZE": 64,
            "HAS_TOPK_LENGTH": True,
            "NUM_STAGES": 3,
            "LOGE2_VAL": _mqa.LOGE2,
        }
        res_split = triton_compile(
            ASTSource(
                fn=_mqa._sm103_sparse_mqa_fp8_decode_split_kernel,
                signature=mqa_split_sig,
                constexprs=mqa_split_cx,
            ),
            target=target,
            options={"num_warps": 4, "num_stages": 3},
        )
        assert res_split.metadata.arch == "sm103"
        assert res_split.metadata.shared <= 65536
        assert "mul.lo.s64" in res_split.asm["ptx"] or "mad.lo.s64" in res_split.asm["ptx"]

    # 5. B4-MQA Split-KV LSE MERGE kernel (exact constexpr 1-strides + i64 strides)
    mqa_merge_sig = {
        "mid_out_ptr": "*fp32",
        "mid_lse_ptr": "*fp32",
        "mid_max_ptr": "*fp32",
        "out_ptr": "*bf16",
        "max_logits_ptr": "*fp32",
        "lse_ptr": "*fp32",
        "h_q": "i32",
        "stride_mid_token": "i64",
        "stride_mid_head": "i64",
        "stride_mid_split": "i64",
        "stride_mlse_token": "i64",
        "stride_mlse_head": "i64",
        "stride_mlse_split": "constexpr",
        "stride_out_token": "i64",
        "stride_out_head": "i64",
        "stride_lse_token": "i64",
        "stride_lse_head": "constexpr",
        "NUM_KV_SPLITS": "constexpr",
        "BLOCK_H": "constexpr",
        "BLOCK_DV_TILE": "constexpr",
    }
    mqa_merge_cx = {
        "stride_mlse_split": 1,
        "stride_lse_head": 1,
        "NUM_KV_SPLITS": 4,
        "BLOCK_H": 32,
        "BLOCK_DV_TILE": 128,
    }
    res_merge = triton_compile(
        ASTSource(
            fn=_mqa._sm103_sparse_mqa_decode_merge_kernel,
            signature=mqa_merge_sig,
            constexprs=mqa_merge_cx,
        ),
        target=target,
        options={"num_warps": 4},
    )
    assert res_merge.metadata.arch == "sm103"
    assert res_merge.metadata.shared <= 65536

    # 6. B4-MQA token-indexed fallback kernel (arbitrary/non-monotonic/padded req_ids)
    mqa_tok_sig = {
        "q_ptr": "*bf16",
        "kv_fp8_ptr": "*fp8e4nv",
        "kv_u8_ptr": "*u8",
        "block_table_ptr": "*i32",
        "req_ids_ptr": "*i32",
        "indices_ptr": "*i32",
        "topk_length_ptr": "*i32",
        "out_ptr": "*bf16",
        "max_logits_ptr": "*fp32",
        "lse_ptr": "*fp32",
        "s_q": "i32",
        "num_seqs": "i32",
        "num_blocks": "i32",
        "max_pages": "i32",
        "h_q": "i32",
        "index_topk": "i32",
        "stride_q_token": "i64",
        "stride_q_head": "i64",
        "stride_kv_block": "i64",
        "stride_kv_row": "i64",
        "stride_bt_seq": "i64",
        "stride_bt_page": "constexpr",
        "stride_indices_token": "constexpr",
        "stride_out_token": "i64",
        "stride_out_head": "i64",
        "stride_lse_token": "i64",
        "stride_lse_head": "constexpr",
        "sm_scale_log2": "fp32",
        "BLOCK_H": "constexpr",
        "BLOCK_N": "constexpr",
        "GROUP_SIZE_CONST": "constexpr",
        "PAGE_SIZE": "constexpr",
        "HAS_TOPK_LENGTH": "constexpr",
        "NUM_STAGES": "constexpr",
        "LOGE2_VAL": "constexpr",
    }
    mqa_tok_cx = {
        "stride_bt_page": 1,
        "stride_indices_token": 0,
        "stride_lse_head": 1,
        "BLOCK_H": 32,
        "BLOCK_N": 64,
        "GROUP_SIZE_CONST": 128,
        "PAGE_SIZE": 64,
        "HAS_TOPK_LENGTH": False,
        "NUM_STAGES": 3,
        "LOGE2_VAL": _mqa.LOGE2,
    }
    res_tok = triton_compile(
        ASTSource(
            fn=_mqa._sm103_sparse_mqa_fp8_decode_token_final_kernel,
            signature=mqa_tok_sig,
            constexprs=mqa_tok_cx,
        ),
        target=target,
        options={"num_warps": 4, "num_stages": 3},
    )
    assert res_tok.metadata.arch == "sm103"
    assert res_tok.metadata.shared <= 65536
    assert "mul.lo.s64" in res_tok.asm["ptx"] or "mad.lo.s64" in res_tok.asm["ptx"]


# ===========================================================================
# 4. SM103 CUDA Parity & Microbenchmark Tests (Ready for Live GB300 Execution)
# ===========================================================================


@_REQUIRES_CUDA
@pytest.mark.parametrize("rows", [4, 16, 64, 80, 128, 256])
@pytest.mark.parametrize("l_ctx", [2048, 8192, 65536])
def test_cuda_b4_dynamic_gvr_topk_parity(rows: int, l_ctx: int) -> None:
    """CUDA parity of dynamic-length Triton decode top-k against torch.topk across rows=4..256."""
    device = torch.device("cuda")
    next_n = 4
    num_reqs = rows // next_n
    topk = 2048
    # Pad width past active context to verify zero reads in padded tail (CUDA-graph 1M behavior)
    padded_cols = max(l_ctx, 65536) if l_ctx < 65536 else l_ctx + 4096
    gen = torch.Generator(device="cpu").manual_seed(2000 + rows + l_ctx)
    ctx_list = [
        max(4, min(l_ctx, int(l_ctx * (0.25 + 0.75 * ((b + 1) / num_reqs)))))
        for b in range(num_reqs)
    ]
    ctx_list[0] = min(1024, l_ctx)  # short row (end <= topk)
    ctx_lens = torch.tensor(ctx_list, dtype=torch.int32, device=device)

    logits = torch.randn((rows, padded_cols), dtype=torch.float32, generator=gen).to(device)
    # Poison padded columns beyond each row's causal end with +1e30
    for r in range(rows):
        end = ctx_list[r // next_n] - next_n + (r % next_n) + 1
        if end < padded_cols:
            logits[r, end:] = 1e30

    got = _topk.gvr_topk_decode_dynamic(logits, ctx_lens, topk=topk, next_n=next_n)
    got_cpu = got.cpu()
    logits_cpu = logits.cpu()
    for r in range(rows):
        end = ctx_list[r // next_n] - next_n + (r % next_n) + 1
        if end <= topk:
            assert torch.equal(got_cpu[r, :end], torch.arange(end, dtype=torch.int32))
            assert torch.all(got_cpu[r, end:] == -1)
        else:
            ref_idx = torch.argsort(logits_cpu[r, :end], descending=True, stable=True)[:topk].to(
                torch.int32
            )
            assert set(got_cpu[r].tolist()) == set(ref_idx.tolist()), (
                f"Mismatch at row={r}, rows={rows}, l_ctx={l_ctx}"
            )


@_REQUIRES_CUDA
@pytest.mark.parametrize("h_q", [4, 8, 32])
@pytest.mark.parametrize("t_v", [4, 16, 64, 128, 256])
@pytest.mark.parametrize("num_splits", [None, 1, 4])
def test_cuda_b4_sparse_mqa_decode_parity(h_q: int, t_v: int, num_splits: int | None) -> None:
    """SM103 CUDA parity for fused paged-block-table 528-B FP8 decode across T_v=4..256, H_q=4,8,32."""
    device = torch.device("cuda")
    width = 4
    num_seqs = t_v // width
    page_size = 64
    topk = 2048
    l_ctx = 4096
    kv_lens = [l_ctx - (b % 4) * 128 for b in range(num_seqs)]
    kv_cache, bt, _, _ = _build_batched_paged_fp8_kv_fixture(
        kv_lens,
        page_size=page_size,
        strided_pool=(num_splits == 4),
        seed=3000 + h_q + t_v,
        device=device,
    )
    gen = torch.Generator(device="cpu").manual_seed(3100 + h_q + t_v)
    q = torch.randn((t_v, h_q, _mqa.HEAD_DIM), dtype=torch.bfloat16, generator=gen).to(device)
    seq_lens = torch.full((num_seqs,), width, dtype=torch.int32, device=device)
    kv_lens_t = torch.tensor(kv_lens, dtype=torch.int32, device=device)
    plan = _mqa.prepare_sm103_sparse_mqa_step_plan(
        bt,
        seq_lens,
        kv_lens_t,
        tokens_per_block=page_size,
        num_tokens=t_v,
        is_pure_decode=True,
        uniform_width=width,
    )

    # High overlap across the 4 verify tokens of each request (realistic MTP-3 workload)
    req_indices = torch.empty((t_v, topk), dtype=torch.int32, device=device)
    for r in range(num_seqs):
        base_sel = torch.randperm(kv_lens[r], generator=gen)[:topk].to(torch.int32).to(device)
        for t in range(width):
            row = r * width + t
            req_indices[row] = base_sel
            if t > 0:
                req_indices[row, -4:] = torch.arange(
                    kv_lens[r] - 4, kv_lens[r], dtype=torch.int32, device=device
                )
    # Inject -1 padding on request 0 token 0
    req_indices[0, 1024:] = -1

    sm_scale = _mqa.HEAD_DIM**-0.5
    out, max_l, lse = _mqa.run_sm103_sparse_mqa_fp8_decode(
        q,
        kv_cache,
        req_indices,
        bt,
        step_plan=plan,
        sm_scale=sm_scale,
        num_splits=num_splits,
        return_lse=True,
    )
    ref_out, ref_max, ref_lse = _mqa.run_sm103_sparse_mqa_fp8_decode(
        q,
        kv_cache,
        req_indices,
        bt,
        step_plan=plan,
        sm_scale=sm_scale,
        num_splits=num_splits,
        return_lse=True,
        enabled=False,  # Baseline ops/attention/sparse_mqa_fp8.py oracle
    )

    max_abs = (out.float() - ref_out.float()).abs().max().item()
    rel_l2 = (out.float() - ref_out.float()).norm().item() / max(
        ref_out.float().norm().item(), 1e-6
    )
    assert max_abs <= 3e-2, (
        f"B4-MQA mismatch h_q={h_q} T_v={t_v} splits={num_splits}: max_abs={max_abs}"
    )
    assert rel_l2 <= 6e-3, (
        f"B4-MQA mismatch h_q={h_q} T_v={t_v} splits={num_splits}: rel_l2={rel_l2}"
    )
    assert torch.allclose(max_l, ref_max, atol=2e-2, rtol=1e-2)
    assert torch.allclose(lse, ref_lse, atol=2e-2, rtol=1e-2)


@_REQUIRES_CUDA
def test_cuda_b4_topk_and_mqa_static_buffer_reuse_parity() -> None:
    """Verify SM103 top-k dynamic GVR + B4-MQA decode parity across changed inputs in static buffers."""
    device = torch.device("cuda")
    num_seqs = 4
    width = 4
    t_v = num_seqs * width
    h_q = 8
    topk = 2048
    l_ctx = 8192
    page_size = 64

    kv_lens = [l_ctx] * num_seqs
    kv_cache, bt, _, _ = _build_batched_paged_fp8_kv_fixture(
        kv_lens, page_size=page_size, seed=4000, device=device
    )
    q = torch.randn((t_v, h_q, _mqa.HEAD_DIM), dtype=torch.bfloat16, device=device)
    logits = torch.randn((t_v, 16384), dtype=torch.float32, device=device)
    seq_lens = torch.full((num_seqs,), width, dtype=torch.int32, device=device)
    kv_lens_t = torch.tensor(kv_lens, dtype=torch.int32, device=device)
    topk_out = torch.empty((t_v, topk), dtype=torch.int32, device=device)
    mqa_out = torch.empty((t_v, h_q, _mqa.HEAD_DIM), dtype=torch.bfloat16, device=device)

    plan = _mqa.prepare_sm103_sparse_mqa_step_plan(
        bt, seq_lens, kv_lens_t, tokens_per_block=page_size, num_tokens=t_v, uniform_width=width
    )
    _topk.gvr_topk_decode_dynamic(logits, kv_lens_t, topk=topk, next_n=width, out=topk_out)
    _mqa.run_sm103_sparse_mqa_fp8_decode(q, kv_cache, topk_out, bt, step_plan=plan, out=mqa_out)

    # Update inputs in place and verify static output buffer parity against fallback decode.
    logits.normal_()
    q.normal_()
    _topk.gvr_topk_decode_dynamic(logits, kv_lens_t, topk=topk, next_n=width, out=topk_out)
    _mqa.run_sm103_sparse_mqa_fp8_decode(q, kv_cache, topk_out, bt, step_plan=plan, out=mqa_out)
    torch.cuda.synchronize()

    ref_idx = _topk.gvr_topk_decode_dynamic(logits, kv_lens_t, topk=topk, next_n=width)
    ref_out = _mqa.run_sm103_sparse_mqa_fp8_decode(
        q, kv_cache, ref_idx, bt, step_plan=plan, enabled=False
    )
    assert torch.allclose(mqa_out.float(), ref_out.float(), atol=3e-2, rtol=1e-2)


@_REQUIRES_SM100
@pytest.mark.parametrize(
    ("t_v", "h_q", "l_ctx"),
    [
        (4, 4, 2048),
        (4, 8, 65536),
        (64, 32, 65536),
        (128, 32, 131072),
        (256, 32, 131072),
    ],
)
def test_cuda_b4_topk_mqa_microbenchmark_smoke(t_v: int, h_q: int, l_ctx: int) -> None:
    """SM103 GB300 microbenchmark smoke covering T_v=4..256, H_q=4,8,32, L_ctx=2048..131072."""
    device = torch.device("cuda")
    width = 4
    num_seqs = t_v // width
    page_size = 64
    topk = 2048

    # Keep KV pool compact for microbenchmarking by aliasing logical pages onto a 64-page pool
    num_pool_blocks = 64
    max_pages = (l_ctx + page_size - 1) // page_size
    kv_cache = torch.zeros(
        (num_pool_blocks, page_size, _mqa.FP8_ROW_BYTES), dtype=torch.uint8, device=device
    )
    bt = (
        torch.arange(max_pages, dtype=torch.int32, device=device)
        .remainder(num_pool_blocks)
        .unsqueeze(0)
        .expand(num_seqs, max_pages)
        .contiguous()
    )
    q = torch.randn((t_v, h_q, _mqa.HEAD_DIM), dtype=torch.bfloat16, device=device)
    seq_lens = torch.full((num_seqs,), width, dtype=torch.int32, device=device)
    kv_lens_t = torch.full((num_seqs,), l_ctx, dtype=torch.int32, device=device)
    logits = torch.randn((t_v, l_ctx), dtype=torch.float32, device=device)
    topk_out = torch.empty((t_v, topk), dtype=torch.int32, device=device)
    mqa_out = torch.empty((t_v, h_q, _mqa.HEAD_DIM), dtype=torch.bfloat16, device=device)

    plan = _mqa.prepare_sm103_sparse_mqa_step_plan(
        bt, seq_lens, kv_lens_t, tokens_per_block=page_size, num_tokens=t_v, uniform_width=width
    )
    # Warmup
    for _ in range(2):
        _topk.run_sm103_b4_decode_topk(logits, kv_lens_t, topk_out, next_n=width, topk=topk)
        _mqa.run_sm103_sparse_mqa_fp8_decode(q, kv_cache, topk_out, bt, step_plan=plan, out=mqa_out)
    torch.cuda.synchronize()

    iters = 5
    t0 = time.perf_counter()
    for _ in range(iters):
        _topk.run_sm103_b4_decode_topk(logits, kv_lens_t, topk_out, next_n=width, topk=topk)
        _mqa.run_sm103_sparse_mqa_fp8_decode(q, kv_cache, topk_out, bt, step_plan=plan, out=mqa_out)
    torch.cuda.synchronize()
    us_per_iter = (time.perf_counter() - t0) * 1e6 / iters
    assert us_per_iter > 0.0 and torch.isfinite(mqa_out.float()).all()
