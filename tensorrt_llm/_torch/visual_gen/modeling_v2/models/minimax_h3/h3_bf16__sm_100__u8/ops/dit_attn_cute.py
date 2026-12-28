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
"""MiniMax-H3 SM 100 / SM 103 2-CTA CuTe-DSL dense attention op, dispatch, and cache (combine-v7b2).

Winning combine-v7b2 defaults (backed by 8xGB200 probe_v7b_dist_v5.json):
  H3_ENABLE_PR24441_2CTA_ATTN=1|0      Master gate (default 1 — active on FLASHINFER/CUTEDSL recipes).
  H3_PR24441_CE_OVERLAP=1|0            Enable 5+2 Copy-Engine P2P overlap on uniform path (default 1).
  H3_PR24441_CE_TAIL_HEADS=1|2|3       Trailing heads computed during CE overlap (default 2 -> 5+2).
  H3_PR24441_EARLY_EXIT=1|0            Fix #1a: Cluster-uniform Pass-1 early-exit on certified[h]==0 (default 1).
  H3_PR24441_ADAPTIVE_SHIFT=1|0        Fix #1b: Adaptive per-head shift + wide [1e-28, 1e32] EX2 check (default 1).
  H3_PR24441_CERT_EXP_BOUND=<float>    Optional certification exponent bound override (default auto).
  H3_PR24441_SHARED_CERTIFY=1|0        Fix #2b: Certify all H=7 heads once across 5+2 CE split (default 1).
  H3_PR24441_FUSED_QK_NORM=0|1         Fix #2a: Fused QK-norm trailer in QKV+P2P (default 0; +9.9 us/L cost).
  H3_PR24441_DELEG_ENABLE=0|1          Fix #3a: 2-CTA ragged asymmetric Q-row delegation (default 0).
  H3_PR24441_DELEG_CE_OVERLAP=0|1      Fix #3b: Option-Z 5+2 CE split inside delegated 2-CTA (default 0).
  H3_PR24441_TAIL_SPLIT=auto|0|1       Wave-saving tail-split policy (default auto).
  H3_PR24441_USE_POLY=auto|0|1         Pass-1 softmax arm (auto=False native MUFU.EX2).
  H3_PR24441_RUNTIME_WEIGHT_SHIFT=1|0  Runtime weight_shift (default 1).
  H3_PR24441_PREWARM=1|0               Prewarm active mode keys up front (default 1).
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable
from typing import TYPE_CHECKING

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from .....catalog.attention.flash_attention_4 import flash_attention_4 as fa4_catalog
from ..kernels.dit_attn_cute import (
    CLUSTER_M,
    PAIR_M,
    SCALE,
    D,
    DitAttnWorkspace,
    N,
    dit_attn_cute_available,
    get_compile_stats,
    r5_pass2_diag_enabled,
    reset_compile_stats,
)
from ..kernels.dit_attn_cute import certify_all_heads as _kernel_certify_all_heads
from ..kernels.dit_attn_cute import prewarm as _kernel_prewarm
from ..kernels.dit_attn_cute import run as _kernel_run
from ..kernels.dit_attn_cute import run_precertified as _kernel_run_precertified
from ..kernels.dit_attn_cute import run_precertified_p2p as _kernel_run_precertified_p2p
from ..kernels.dit_attn_cute import run_ragged as _kernel_run_ragged
from ..kernels.dit_attn_cute import run_ragged_p2p as _kernel_run_ragged_p2p
from ..kernels.dit_attn_tail_p2p_triton import (
    launch_dit_attn_tail_p2p,
    launch_dit_attn_tail_p2p_uniform,
    prewarm_tail_p2p,
    r5_tail_split_enabled,
    r5_tail_split_main_rows,
    tail_p2p_triton_available,
)
from .target_policy import get_target_policy

if TYPE_CHECKING:
    from ..kernels.fmha_delegation import H3FmhaDelegationPlan

MIN_DISPATCH_SEQ_LEN = 2048
_MIN_KEY_ROWS_TO_SPLIT = 4 * N + 1
_TAIL_KEY_SPLITS = 16


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def pr24441_2cta_attn_enabled() -> bool:
    return _env_bool("H3_ENABLE_PR24441_2CTA_ATTN", get_target_policy().default_pr24441_2cta_attn)


def pr24441_ce_overlap_enabled() -> bool:
    return _env_bool("H3_PR24441_CE_OVERLAP", True)


def pr24441_shared_certify_enabled() -> bool:
    return _env_bool("H3_PR24441_SHARED_CERTIFY", True)


def pr24441_fused_qk_norm_enabled() -> bool:
    """Return True only when fused QK-norm trailer emission is explicitly enabled (default False)."""
    return _env_bool("H3_PR24441_FUSED_QK_NORM", False)


def pr24441_early_exit_enabled() -> bool:
    return _env_bool("H3_PR24441_EARLY_EXIT", True)


def pr24441_adaptive_shift_enabled() -> bool:
    return _env_bool("H3_PR24441_ADAPTIVE_SHIFT", True)


def pr24441_ce_tail_heads() -> int:
    raw = os.environ.get("H3_PR24441_CE_TAIL_HEADS")
    if raw is None or not raw.strip():
        return 2
    try:
        return max(1, int(raw.strip()))
    except ValueError:
        return 2


def r4_attn_p2p_epilogue_enabled() -> bool:
    """Feature 1 Option A: direct MNNVL P2P output epilogue inside dit_attn_cute Pass1/Pass2."""
    return _env_bool("H3_R4_ATTN_P2P_EPILOGUE", True)


def r4_ce_split_heads() -> int:
    """Feature 1 Option B: explicit leading CE head count (e.g. 6 for 6+1 split); <=0 uses legacy tail."""
    raw = os.environ.get("H3_R4_CE_SPLIT_HEADS", "").strip()
    if not raw:
        return 0
    try:
        return max(0, int(raw))
    except ValueError:
        return 0


def r4_ce_sm_self_copy_enabled() -> bool:
    """Feature 1 Option B: offload local self-peer copy from CE onto SM (frees 1/8 CE time)."""
    return _env_bool("H3_R4_CE_SM_SELF_COPY", False)


def r4_persistent_pass1_enabled() -> bool:
    """Feature 2 Mode B: 76-cluster persistent LPT work-stealing Pass-1 scheduler."""
    return _env_bool("H3_R4_PERSISTENT_PASS1", False)


def r4_fused_qk_norm_v2_enabled() -> bool:
    """Feature 3: atomic-free 1-write-per-CTA fused QK-norm certification v2 in QKV+P2P."""
    return _env_bool("H3_R4_FUSED_QK_NORM_V2", True)


def resolve_ce_tail_heads(heads: int, *, tail_heads: int | None = None) -> int:
    """Resolve trailing head count for CE overlap respecting ``H3_R4_CE_SPLIT_HEADS``."""
    if tail_heads is not None:
        return max(1, min(int(tail_heads), max(1, heads - 1)))
    split_h = r4_ce_split_heads()
    if split_h > 0 and heads > 1:
        eff_first = min(split_h, heads - 1)
        return heads - eff_first
    return min(pr24441_ce_tail_heads(), max(1, heads - 1))


def pr24441_tail_split_mode() -> str:
    raw = os.environ.get("H3_PR24441_TAIL_SPLIT", "auto").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return "0"
    if raw in ("1", "true", "yes", "on", "force"):
        return "1"
    return "auto"


def pr24441_prewarm_enabled() -> bool:
    return _env_bool("H3_PR24441_PREWARM", True)


def pr24441_runtime_weight_shift_enabled() -> bool:
    return _env_bool("H3_PR24441_RUNTIME_WEIGHT_SHIFT", True)


def tail_split_rows(
    seq_q: int,
    seq_k: int,
    heads: int,
    num_sms: int,
    *,
    mode: str | None = None,
) -> int:
    """Return main-prefix row count to hand to 2-CTA ``dit_attn_cute``, or 0 for no split."""
    eff_mode = pr24441_tail_split_mode() if mode is None else mode.strip().lower()
    if eff_mode in ("0", "false", "no", "off"):
        return 0
    tail = seq_q % CLUSTER_M
    main = seq_q - tail
    if main == 0 or tail == 0 or tail > PAIR_M:
        return 0
    if seq_k < _MIN_KEY_ROWS_TO_SPLIT:
        return 0
    num_clusters = max(1, num_sms // 2)
    if 2 * heads > num_clusters:
        return 0
    if eff_mode in ("1", "true", "yes", "on", "force"):
        return main
    main_clusters = heads * (main // CLUSTER_M)
    rounds_main = -(-main_clusters // num_clusters)
    rounds_single = -(-(main_clusters + heads) // num_clusters)
    return main if rounds_main < rounds_single else 0


def apart_adds_a_round(
    heads: int,
    query_rows: int,
    num_sms: int,
    *,
    tail_heads: int = 2,
) -> bool:
    """Return True if splitting ``heads`` into ``(heads - tail_heads) + tail_heads`` adds a wave."""
    if tail_heads < 1 or heads <= tail_heads or query_rows <= 0:
        return True
    num_clusters = max(1, num_sms // 2)
    clusters_per_head = -(-query_rows // CLUSTER_M)
    first_heads = heads - tail_heads
    apart = -(-first_heads * clusters_per_head // num_clusters) + -(
        -tail_heads * clusters_per_head // num_clusters
    )
    whole = -(-heads * clusters_per_head // num_clusters)
    return apart > whole


def should_use_last_head_apart(
    heads: int,
    query_rows: int,
    num_sms: int,
    *,
    tail_heads: int = 2,
    force: bool = False,
) -> bool:
    """Return whether ``forward_last_head_apart`` should engage for CE overlap."""
    if tail_heads < 1 or heads <= tail_heads or query_rows <= 0:
        return False
    if force:
        return True
    return not apart_adds_a_round(heads, query_rows, num_sms, tail_heads=tail_heads)


def can_dispatch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale: float | None = None,
    min_seq_len: int = MIN_DISPATCH_SEQ_LEN,
) -> bool:
    """Check whether BF16 NHD inputs match the SM100/SM103 2-CTA DiT kernel contract."""
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        return False
    if q.shape[0] != 1 or k.shape[0] != 1 or v.shape[0] != 1:
        return False
    if q.shape[3] != D or k.shape[3] != D or v.shape[3] != D:
        return False
    if q.shape[2] != k.shape[2] or q.shape[2] != v.shape[2] or q.shape[2] == 0:
        return False
    if k.shape[1] != v.shape[1]:
        return False
    if q.shape[1] < min_seq_len or k.shape[1] < min_seq_len:
        return False
    if q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16:
        return False
    if scale is not None and not math.isclose(float(scale), SCALE, rel_tol=1e-5, abs_tol=1e-7):
        return False
    if not q.is_cuda or q.device != k.device or q.device != v.device:
        return False
    return dit_attn_cute_available(q.device)


def _device_num_sms(device: torch.device) -> int:
    return int(torch.cuda.get_device_properties(device).multi_processor_count)


class H3DitAttnCute(OpWrapper):
    """SM 100 / SM 103 2-CTA CuTe-DSL unmasked BF16 self-attention for MiniMax-H3 DiT."""

    ARCHS = frozenset({Arch.SM_100})
    CELLS = (
        Cell("H3 DiT 8-way Ulysses single step", dict(q_len=4096, kv_len=4096, heads=7)),
        Cell("H3 DiT uneven query vs key", dict(q_len=513, kv_len=500, heads=7)),
        Cell("H3 DiT full VGX shape", dict(q_len=37912, kv_len=37912, heads=7)),
    )

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
        workspace: DitAttnWorkspace | None = None,
        use_polynomial: bool | None = None,
        runtime_weight_shift: bool | None = None,
        early_exit: bool | None = None,
        adaptive_shift: bool | None = None,
        fused_norm_partials: torch.Tensor | None = None,
        rank_m_tiles: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return _kernel_run(
            q,
            k,
            v,
            out=out,
            workspace=workspace,
            use_polynomial=use_polynomial,
            runtime_weight_shift=runtime_weight_shift,
            early_exit=early_exit,
            adaptive_shift=adaptive_shift,
            fused_norm_partials=fused_norm_partials,
            rank_m_tiles=rank_m_tiles,
        )

    def reference(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> torch.Tensor:
        qh = q.transpose(1, 2).float()
        kh = k.transpose(1, 2).float()
        vh = v.transpose(1, 2).float()
        out = torch.nn.functional.scaled_dot_product_attention(
            qh, kh, vh, dropout_p=0.0, is_causal=False, scale=SCALE
        )
        return out.transpose(1, 2).to(q.dtype)


h3_dit_attn_cute = H3DitAttnCute()


class H3DitAttnCuteCache:
    """Per-device workspace, shared certification, ragged delegation, and prewarm orchestration."""

    def __init__(self) -> None:
        self._workspaces: dict[int, DitAttnWorkspace] = {}
        self._prewarmed: set[tuple[object, ...]] = set()
        self._fa4_tail_prewarmed: set[tuple[int, int]] = set()

    def workspace(self, device: torch.device) -> DitAttnWorkspace:
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        ws = self._workspaces.get(dev_idx)
        if ws is None:
            ws = DitAttnWorkspace(device)
            self._workspaces[dev_idx] = ws
        return ws

    def cleanup(self) -> None:
        self._workspaces.clear()
        self._prewarmed.clear()
        self._fa4_tail_prewarmed.clear()

    def maybe_prewarm(
        self,
        *,
        device: torch.device,
        heads: int,
        kv_len: int,
        ce_overlap: bool,
        tail_split_active: bool,
        apart_tail_heads: int = 2,
        include_ragged: bool | None = None,
        include_ragged_p2p: bool | None = None,
        include_r5_tail_p2p: bool | None = None,
        include_fused_cert: bool | None = None,
        include_legacy_full_apart: bool | None = None,
        include_p2p: bool | None = None,
        include_persistent_pass1: bool | None = None,
        extra_head_counts: tuple[int, ...] = (),
        use_polynomial: bool | None = None,
        runtime_weight_shift: bool | None = None,
    ) -> None:
        if not pr24441_prewarm_enabled():
            return
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        eff_legacy_apart = (
            (ce_overlap and not pr24441_shared_certify_enabled())
            if include_legacy_full_apart is None
            else bool(include_legacy_full_apart)
        )
        eff_include_ragged = False if include_ragged is None else bool(include_ragged)
        eff_include_ragged_p2p = False if include_ragged_p2p is None else bool(include_ragged_p2p)
        eff_include_r5_tail = (
            r5_tail_split_main_rows(37912, 37912, heads=heads, num_sms=_device_num_sms(device)) > 0
            if include_r5_tail_p2p is None
            else bool(include_r5_tail_p2p)
        )
        eff_include_fused = (
            (pr24441_fused_qk_norm_enabled() or r4_fused_qk_norm_v2_enabled())
            if include_fused_cert is None
            else bool(include_fused_cert)
        )
        eff_include_p2p = (
            r4_attn_p2p_epilogue_enabled() if include_p2p is None else bool(include_p2p)
        )
        eff_include_persist = (
            r4_persistent_pass1_enabled()
            if include_persistent_pass1 is None
            else bool(include_persistent_pass1)
        )
        extra_set = {int(c) for c in extra_head_counts if int(c) > 0}
        if os.environ.get("H3_R4_HEAD_COUNTS", "").strip() or os.environ.get(
            "H3_R4_HEAD_BALANCE", ""
        ).strip().lower() not in ("", "0", "false", "no", "off"):
            extra_set.update((6, 7, 8))
        extra_hc = tuple(sorted(extra_set))
        key = (
            dev_idx,
            heads,
            ce_overlap,
            apart_tail_heads if ce_overlap else 0,
            eff_legacy_apart,
            eff_include_ragged,
            eff_include_ragged_p2p,
            eff_include_fused,
            eff_include_p2p,
            eff_include_persist,
            extra_hc,
            use_polynomial,
        )
        if key not in self._prewarmed:
            _kernel_prewarm(
                device=device,
                heads=heads,
                kv_len_hint=max(kv_len, 37912),
                include_last_head_apart=ce_overlap,
                apart_tail_heads=apart_tail_heads,
                include_ragged=eff_include_ragged,
                include_ragged_p2p=eff_include_ragged_p2p,
                include_fused_cert=eff_include_fused,
                include_legacy_full_apart=eff_legacy_apart,
                include_p2p=eff_include_p2p,
                include_persistent_pass1=eff_include_persist,
                extra_head_counts=extra_hc,
                use_polynomial=use_polynomial,
                runtime_weight_shift=runtime_weight_shift,
            )
            max_rows = max(kv_len, 40960)
            ws = self.workspace(device)
            max_clusters = ((max_rows + CLUSTER_M - 1) // CLUSTER_M) * max(heads, 12)
            ws.buffers_v7b(
                total_clusters_a=max_clusters,
                heads=max(heads, 12),
                norm_tiles=(max_rows + 255) // 256,
                total_clusters_b=max_clusters,
            )
            if eff_include_persist:
                ws.work_ctrl(128)
            self._prewarmed.add(key)

        if eff_include_r5_tail and tail_p2p_triton_available():
            prewarm_tail_p2p(device, heads=heads)

        if tail_split_active and fa4_catalog.split_key_available():
            fa4_key = (dev_idx, heads)
            if fa4_key not in self._fa4_tail_prewarmed:
                q_dummy = torch.empty((1, 16, heads, D), dtype=torch.bfloat16, device=device)
                k_dummy = torch.empty((1, 1024, heads, D), dtype=torch.bfloat16, device=device)
                v_dummy = torch.empty((1, 1024, heads, D), dtype=torch.bfloat16, device=device)
                fa4_catalog.split_key_forward(
                    q_dummy,
                    k_dummy,
                    v_dummy,
                    softmax_scale=SCALE,
                    num_splits=_TAIL_KEY_SPLITS,
                )
                self._fa4_tail_prewarmed.add(fa4_key)

    def _run_tail_fa4(
        self,
        q_tail: torch.Tensor,
        k_real: torch.Tensor,
        v_real: torch.Tensor,
        *,
        out_tail: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return fa4_catalog.split_key_forward(
            q_tail,
            k_real,
            v_real,
            softmax_scale=SCALE,
            seqused_k=None,
            out=out_tail,
            num_splits=_TAIL_KEY_SPLITS,
            two_cta=False,
        )

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        valid_seq_len: int | None = None,
        out: torch.Tensor | None = None,
        tail_split_mode: str | None = None,
        use_polynomial: bool | None = None,
        runtime_weight_shift: bool | None = None,
        early_exit: bool | None = None,
        adaptive_shift: bool | None = None,
        fused_norm_partials: torch.Tensor | None = None,
        rank_m_tiles: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Dense self-attention with optional valid-KV slicing, fused QK norms, and tail split."""
        full_q_len = int(q.shape[1])
        heads = int(q.shape[2])
        eff_q = full_q_len if valid_seq_len is None else min(full_q_len, int(valid_seq_len))
        eff_k = (
            int(k.shape[1]) if valid_seq_len is None else min(int(k.shape[1]), int(valid_seq_len))
        )
        q_real = q[:, :eff_q] if eff_q < full_q_len else q
        k_real = k[:, :eff_k] if eff_k < int(k.shape[1]) else k
        v_real = v[:, :eff_k] if eff_k < int(v.shape[1]) else v

        num_sms = _device_num_sms(q.device)
        main_rows = tail_split_rows(eff_q, eff_k, heads, num_sms, mode=tail_split_mode)
        if main_rows > 0 and not fa4_catalog.split_key_available():
            main_rows = 0

        self.maybe_prewarm(
            device=q.device,
            heads=heads,
            kv_len=eff_k,
            ce_overlap=False,
            tail_split_active=(main_rows > 0),
            apart_tail_heads=resolve_ce_tail_heads(heads),
            include_p2p=False,
            include_fused_cert=(fused_norm_partials is not None),
            use_polynomial=use_polynomial,
            runtime_weight_shift=runtime_weight_shift,
        )

        if out is None:
            out = torch.empty_like(q)
        ws = self.workspace(q.device)
        use_persist = r4_persistent_pass1_enabled()

        if main_rows > 0:
            if use_persist:
                group_tiles = (main_rows + CLUSTER_M - 1) // CLUSTER_M
                flags_a, _, certified, head_shifts = _kernel_certify_all_heads(
                    q=q_real[:, :main_rows],
                    k=k_real,
                    kv_len=eff_k,
                    heads=heads,
                    workspace=ws,
                    total_clusters_a=group_tiles * heads,
                    fused_norm_partials=fused_norm_partials,
                    rank_m_tiles=rank_m_tiles,
                    use_polynomial=use_polynomial,
                    adaptive_shift=adaptive_shift,
                )
                _kernel_run_precertified(
                    q_real[:, :main_rows],
                    k_real,
                    v_real,
                    out[:, :main_rows],
                    flags=flags_a,
                    certified=certified,
                    head_shifts=head_shifts,
                    use_polynomial=use_polynomial,
                    early_exit=early_exit,
                    persistent_pass1=True,
                    workspace=ws,
                )
            else:
                h3_dit_attn_cute(
                    q_real[:, :main_rows],
                    k_real,
                    v_real,
                    out=out[:, :main_rows],
                    workspace=ws,
                    use_polynomial=use_polynomial,
                    runtime_weight_shift=runtime_weight_shift,
                    early_exit=early_exit,
                    adaptive_shift=adaptive_shift,
                    fused_norm_partials=fused_norm_partials,
                    rank_m_tiles=rank_m_tiles,
                )
            self._run_tail_fa4(
                q_real[:, main_rows:eff_q],
                k_real,
                v_real,
                out_tail=out[:, main_rows:eff_q],
            )
        else:
            out_slice = out[:, :eff_q] if eff_q < full_q_len else out
            if use_persist:
                group_tiles = (eff_q + CLUSTER_M - 1) // CLUSTER_M
                flags_a, _, certified, head_shifts = _kernel_certify_all_heads(
                    q=q_real,
                    k=k_real,
                    kv_len=eff_k,
                    heads=heads,
                    workspace=ws,
                    total_clusters_a=group_tiles * heads,
                    fused_norm_partials=fused_norm_partials,
                    rank_m_tiles=rank_m_tiles,
                    use_polynomial=use_polynomial,
                    adaptive_shift=adaptive_shift,
                )
                _kernel_run_precertified(
                    q_real,
                    k_real,
                    v_real,
                    out_slice,
                    flags=flags_a,
                    certified=certified,
                    head_shifts=head_shifts,
                    use_polynomial=use_polynomial,
                    early_exit=early_exit,
                    persistent_pass1=True,
                    workspace=ws,
                )
            else:
                h3_dit_attn_cute(
                    q_real,
                    k_real,
                    v_real,
                    out=out_slice,
                    workspace=ws,
                    use_polynomial=use_polynomial,
                    runtime_weight_shift=runtime_weight_shift,
                    early_exit=early_exit,
                    adaptive_shift=adaptive_shift,
                    fused_norm_partials=fused_norm_partials,
                    rank_m_tiles=rank_m_tiles,
                )

        if eff_q < full_q_len:
            out[:, eff_q:].zero_()
        return out

    def forward_p2p(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        peer_ptrs: torch.Tensor,
        peer_offsets: torch.Tensor,
        me_rank: int,
        global_head_offset: int,
        pad_end: int,
        valid_seq_len: int | None = None,
        use_polynomial: bool | None = None,
        early_exit: bool | None = None,
        adaptive_shift: bool | None = None,
        persistent_pass1: bool | None = None,
        fused_norm_partials: torch.Tensor | None = None,
        rank_m_tiles: torch.Tensor | None = None,
        tail_split: bool | None = None,
        block_idx: int = -1,
        record_warmup_pass2: bool = False,
    ) -> None:
        """Feature 1 Option A + Round-5 Symbolic Tail-Row Split writing directly to MNNVL P2P.

        When ``H3_R5_TAIL_SPLIT=1`` and ``0 < eff_q % 512 <= 64`` (e.g. bike_repair=6, V00=24,
        V03=5, V19=10; skipped on V11 where tail=510), the main 2-CTA CuTe-DSL P2P kernel covers
        ``[0, S_main)`` with ``pad_end = S_main`` (0 recompiles, saves 7 wasted clusters/rank) and
        the unified symbolic Triton split-KV P2P tail kernel writes exact FP32-reduced rows
        ``[S_main, eff_q)`` PLUS zero-pad ``[eff_q, pad_end)`` directly into ``peer_ptrs`` with
        ZERO extra barrier and ZERO local HBM output buffer.
        """
        full_q_len = int(q.shape[1])
        heads = int(q.shape[2])
        eff_q = full_q_len if valid_seq_len is None else min(full_q_len, int(valid_seq_len))
        eff_k = (
            int(k.shape[1]) if valid_seq_len is None else min(int(k.shape[1]), int(valid_seq_len))
        )
        q_real = q[:, :eff_q] if eff_q < full_q_len else q
        k_real = k[:, :eff_k] if eff_k < int(k.shape[1]) else k
        v_real = v[:, :eff_k] if eff_k < int(v.shape[1]) else v
        eff_persist = (
            r4_persistent_pass1_enabled() if persistent_pass1 is None else bool(persistent_pass1)
        )
        num_sms = _device_num_sms(q.device)
        s_main = r5_tail_split_main_rows(
            eff_q, eff_k, enabled=tail_split, heads=heads, num_sms=num_sms
        )
        use_r5_tail = s_main > 0 and tail_p2p_triton_available()

        self.maybe_prewarm(
            device=q.device,
            heads=heads,
            kv_len=eff_k,
            ce_overlap=False,
            tail_split_active=False,
            include_p2p=True,
            include_r5_tail_p2p=use_r5_tail,
            include_persistent_pass1=eff_persist,
            use_polynomial=use_polynomial,
        )

        ws = self.workspace(q.device)
        q_main = q_real[:, :s_main] if use_r5_tail else q_real
        main_rows = s_main if use_r5_tail else eff_q
        main_pad_end = s_main if use_r5_tail else pad_end
        group_tiles = (main_rows + CLUSTER_M - 1) // CLUSTER_M
        flags_a, _, certified, head_shifts = _kernel_certify_all_heads(
            q=q_main,
            k=k_real,
            kv_len=eff_k,
            heads=heads,
            workspace=ws,
            total_clusters_a=group_tiles * heads,
            fused_norm_partials=fused_norm_partials,
            rank_m_tiles=rank_m_tiles,
            use_polynomial=use_polynomial,
            adaptive_shift=adaptive_shift,
        )
        _kernel_run_precertified_p2p(
            q_main,
            k_real,
            v_real,
            peer_ptrs=peer_ptrs,
            peer_offsets=peer_offsets,
            me_rank=me_rank,
            global_head_offset=global_head_offset,
            pad_end=main_pad_end,
            flags=flags_a,
            certified=certified,
            head_shifts=head_shifts,
            use_polynomial=use_polynomial,
            early_exit=early_exit,
            persistent_pass1=eff_persist,
            block_idx=block_idx,
            record_warmup_pass2=record_warmup_pass2,
            workspace=ws,
        )
        if use_r5_tail:
            launch_dit_attn_tail_p2p_uniform(
                q_real,
                k_real,
                v_real,
                s_main=s_main,
                eff_q=eff_q,
                eff_k=eff_k,
                pad_end=pad_end,
                peer_ptrs=peer_ptrs,
                peer_offsets=peer_offsets,
                global_head_offset=global_head_offset,
            )

    def forward_last_head_apart(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        between: Callable[[torch.Tensor], None],
        valid_seq_len: int | None = None,
        tail_split_mode: str | None = None,
        tail_heads: int = 2,
        force_apart: bool = False,
        use_polynomial: bool | None = None,
        runtime_weight_shift: bool | None = None,
        early_exit: bool | None = None,
        adaptive_shift: bool | None = None,
        shared_certify: bool | None = None,
        fused_norm_partials: torch.Tensor | None = None,
        rank_m_tiles: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, int] | None:
        """Compute heads ``0..H-tail_heads-1`` first, invoke ``between(first_out)``, then tail heads.

        Fix #2: when ``shared_certify=True`` (default), certifies ALL ``H`` heads ONCE (consuming
        the fused 48 KiB QK-norm trailer when supplied, else a single 7-head norm scan) and shares
        ``certified`` / ``head_shifts`` slices across Call 1 and Call 2 with 0 duplicated scans.
        """
        full_q_len = int(q.shape[1])
        heads = int(q.shape[2])
        eff_q = full_q_len if valid_seq_len is None else min(full_q_len, int(valid_seq_len))
        eff_k = (
            int(k.shape[1]) if valid_seq_len is None else min(int(k.shape[1]), int(valid_seq_len))
        )
        q_real = q[:, :eff_q] if eff_q < full_q_len else q
        k_real = k[:, :eff_k] if eff_k < int(k.shape[1]) else k
        v_real = v[:, :eff_k] if eff_k < int(v.shape[1]) else v

        num_sms = _device_num_sms(q.device)
        main_rows = tail_split_rows(eff_q, eff_k, heads, num_sms, mode=tail_split_mode)
        if main_rows > 0 and not fa4_catalog.split_key_available():
            main_rows = 0
        rows = main_rows if main_rows > 0 else eff_q

        if not should_use_last_head_apart(
            heads, rows, num_sms, tail_heads=tail_heads, force=force_apart
        ):
            return None

        eff_shared = (
            pr24441_shared_certify_enabled() if shared_certify is None else bool(shared_certify)
        )
        self.maybe_prewarm(
            device=q.device,
            heads=heads,
            kv_len=eff_k,
            ce_overlap=True,
            tail_split_active=(main_rows > 0),
            apart_tail_heads=tail_heads,
            include_legacy_full_apart=(not eff_shared),
            use_polynomial=use_polynomial,
            runtime_weight_shift=runtime_weight_shift,
        )

        ws = self.workspace(q.device)
        first = heads - tail_heads
        first_out = q.new_empty((1, rows, first, D))
        last_out = q.new_empty((1, rows, tail_heads, D))

        if eff_shared:
            use_persist = r4_persistent_pass1_enabled()
            group_tiles = (rows + CLUSTER_M - 1) // CLUSTER_M
            flags_a, flags_b, certified, head_shifts = _kernel_certify_all_heads(
                q=q_real[:, :rows],
                k=k_real,
                kv_len=eff_k,
                heads=heads,
                workspace=ws,
                total_clusters_a=group_tiles * first,
                total_clusters_b=group_tiles * tail_heads,
                fused_norm_partials=fused_norm_partials,
                rank_m_tiles=rank_m_tiles,
                use_polynomial=use_polynomial,
                adaptive_shift=adaptive_shift,
            )
            _kernel_run_precertified(
                q_real[:, :rows, :first],
                k_real[:, :, :first],
                v_real[:, :, :first],
                first_out,
                flags=flags_a,
                certified=certified[:first],
                head_shifts=head_shifts[:first],
                use_polynomial=use_polynomial,
                early_exit=early_exit,
                persistent_pass1=use_persist,
                workspace=ws,
            )
            between(first_out)
            _kernel_run_precertified(
                q_real[:, :rows, first:],
                k_real[:, :, first:],
                v_real[:, :, first:],
                last_out,
                flags=flags_b,
                certified=certified[first:],
                head_shifts=head_shifts[first:],
                use_polynomial=use_polynomial,
                early_exit=early_exit,
                persistent_pass1=use_persist,
                workspace=ws,
            )
        else:
            h3_dit_attn_cute(
                q_real[:, :rows, :first],
                k_real[:, :, :first],
                v_real[:, :, :first],
                out=first_out,
                workspace=ws,
                use_polynomial=use_polynomial,
                runtime_weight_shift=runtime_weight_shift,
                early_exit=early_exit,
                adaptive_shift=adaptive_shift,
            )
            between(first_out)
            h3_dit_attn_cute(
                q_real[:, :rows, first:],
                k_real[:, :, first:],
                v_real[:, :, first:],
                out=last_out,
                workspace=ws,
                use_polynomial=use_polynomial,
                runtime_weight_shift=runtime_weight_shift,
                early_exit=early_exit,
                adaptive_shift=adaptive_shift,
            )

        tail_out: torch.Tensor | None = None
        if main_rows > 0:
            tail_out = q.new_empty((1, eff_q - main_rows, heads, D))
            self._run_tail_fa4(
                q_real[:, main_rows:eff_q],
                k_real,
                v_real,
                out_tail=tail_out,
            )

        return first_out, last_out, tail_out, rows

    def forward_ragged(
        self,
        q_rag: torch.Tensor,
        k_rag: torch.Tensor,
        v_rag: torch.Tensor,
        *,
        plan: "H3FmhaDelegationPlan",
        out: torch.Tensor | None = None,
        fused_norm_partials: torch.Tensor | None = None,
        rank_m_tiles: torch.Tensor | None = None,
        between: Callable[[torch.Tensor], None] | None = None,
        use_ce_split: bool = False,
        use_polynomial: bool | None = None,
        early_exit: bool | None = None,
        adaptive_shift: bool | None = None,
    ) -> torch.Tensor:
        """Fix #3: 2-CTA wave-packed ragged attention for asymmetric Q-row delegation.

        ``q_rag`` has shape ``[plan.local_total_q, 1, 128]`` with every task aligned to ``PAIR_M=256``;
        ``k_rag`` and ``v_rag`` have shape ``[plan.local_num_tasks * plan.valid_seq_len, 1, 128]``
        (zero-copy transposed to ``[S_kv, B_r, 128]`` with stride ``(128, S_kv*128, 1)``).
        """
        b_r = plan.local_num_tasks
        s_kv = plan.valid_seq_len
        if b_r <= 0 or plan.local_total_q <= 0 or s_kv <= 0:
            return torch.empty_like(q_rag) if out is None else out

        self.maybe_prewarm(
            device=q_rag.device,
            heads=plan.heads_per_rank,
            kv_len=s_kv,
            ce_overlap=False,
            tail_split_active=False,
            include_ragged=True,
            use_polynomial=use_polynomial,
        )

        if out is None:
            out = torch.empty_like(q_rag)
        k_sbd = k_rag.view(b_r, s_kv, D).transpose(0, 1)
        v_sbd = v_rag.view(b_r, s_kv, D).transpose(0, 1)
        ws = self.workspace(q_rag.device)

        do_split = (
            use_ce_split
            and between is not None
            and plan.dit_2cta_table_call1_dev is not None
            and plan.dit_2cta_table_call2_dev is not None
            and plan.dit_2cta_call1_clusters > 0
            and plan.dit_2cta_call2_clusters > 0
        )

        use_persist = r4_persistent_pass1_enabled()
        if do_split:
            flags_a, flags_b, certified, head_shifts = _kernel_certify_all_heads(
                kv_len=s_kv,
                heads=b_r,
                workspace=ws,
                total_clusters_a=plan.dit_2cta_call1_clusters,
                total_clusters_b=plan.dit_2cta_call2_clusters,
                fused_norm_partials=fused_norm_partials,
                rank_m_tiles=rank_m_tiles,
                ragged_q=q_rag,
                ragged_k=k_sbd,
                task_q_meta=plan.local_task_q_meta_dev,
                use_polynomial=use_polynomial,
                adaptive_shift=adaptive_shift,
            )
            _kernel_run_ragged(
                q_rag,
                k_sbd,
                v_sbd,
                out,
                task_table=plan.dit_2cta_table_call1_dev,
                total_clusters=plan.dit_2cta_call1_clusters,
                flags=flags_a,
                certified=certified,
                head_shifts=head_shifts,
                use_polynomial=use_polynomial,
                early_exit=early_exit,
                persistent_pass1=use_persist,
                workspace=ws,
            )
            assert between is not None
            between(out)
            _kernel_run_ragged(
                q_rag,
                k_sbd,
                v_sbd,
                out,
                task_table=plan.dit_2cta_table_call2_dev,
                total_clusters=plan.dit_2cta_call2_clusters,
                flags=flags_b,
                certified=certified,
                head_shifts=head_shifts,
                use_polynomial=use_polynomial,
                early_exit=early_exit,
                persistent_pass1=use_persist,
                workspace=ws,
            )
            return out

        assert plan.dit_2cta_table_all_dev is not None
        flags_a, _, certified, head_shifts = _kernel_certify_all_heads(
            kv_len=s_kv,
            heads=b_r,
            workspace=ws,
            total_clusters_a=plan.dit_2cta_total_clusters,
            fused_norm_partials=fused_norm_partials,
            rank_m_tiles=rank_m_tiles,
            ragged_q=q_rag,
            ragged_k=k_sbd,
            task_q_meta=plan.local_task_q_meta_dev,
            use_polynomial=use_polynomial,
            adaptive_shift=adaptive_shift,
        )
        return _kernel_run_ragged(
            q_rag,
            k_sbd,
            v_sbd,
            out,
            task_table=plan.dit_2cta_table_all_dev,
            total_clusters=plan.dit_2cta_total_clusters,
            flags=flags_a,
            certified=certified,
            head_shifts=head_shifts,
            use_polynomial=use_polynomial,
            early_exit=early_exit,
            persistent_pass1=use_persist,
            workspace=ws,
        )

    def forward_ragged_p2p(
        self,
        q_rag: torch.Tensor,
        k_rag: torch.Tensor,
        v_rag: torch.Tensor,
        *,
        plan: "H3FmhaDelegationPlan",
        peer_ptrs: torch.Tensor,
        peer_offsets: torch.Tensor,
        pad_end: int,
        fused_norm_partials: torch.Tensor | None = None,
        rank_m_tiles: torch.Tensor | None = None,
        use_polynomial: bool | None = None,
        early_exit: bool | None = None,
        adaptive_shift: bool | None = None,
        block_idx: int = -1,
        inline_exact: bool | None = None,
    ) -> None:
        """Round-5 Wave-Bounded Ragged 2-CTA attention with Direct-MNNVL P2P output epilogue.

        Preserves fused QK-norm v2 certification, exact Pass-2 online-max fallback, zero local
        HBM O buffer, and clean stacking with ``H3_R5_TAIL_SPLIT`` (when ``plan.dit_2cta_tail_s_main > 0``).
        """
        b_r = plan.local_num_tasks
        s_kv = plan.valid_seq_len
        if (
            b_r <= 0
            or plan.local_total_q <= 0
            or s_kv <= 0
            or plan.dit_2cta_p2p_table_dev is None
            or plan.dit_2cta_p2p_total_clusters <= 0
        ):
            return

        s_main = int(plan.dit_2cta_tail_s_main)
        use_r5_tail = (
            s_main > 0
            and plan.dit_2cta_tail_meta_dev is not None
            and plan.dit_2cta_tail_num_tasks > 0
            and tail_p2p_triton_available()
        )
        self.maybe_prewarm(
            device=q_rag.device,
            heads=plan.heads_per_rank,
            kv_len=s_kv,
            ce_overlap=False,
            tail_split_active=False,
            include_ragged_p2p=True,
            include_r5_tail_p2p=use_r5_tail,
            use_polynomial=use_polynomial,
        )

        k_sbd = k_rag.view(b_r, s_kv, D).transpose(0, 1)
        v_sbd = v_rag.view(b_r, s_kv, D).transpose(0, 1)
        ws = self.workspace(q_rag.device)
        main_pad_end = s_main if use_r5_tail else int(pad_end)

        flags_a, _, certified, head_shifts = _kernel_certify_all_heads(
            kv_len=s_kv,
            heads=b_r,
            workspace=ws,
            total_clusters_a=plan.dit_2cta_p2p_total_clusters,
            fused_norm_partials=fused_norm_partials,
            rank_m_tiles=rank_m_tiles,
            ragged_q=q_rag,
            ragged_k=k_sbd,
            task_q_meta=plan.local_task_q_meta_dev,
            use_polynomial=use_polynomial,
            adaptive_shift=adaptive_shift,
        )
        _kernel_run_ragged_p2p(
            q_rag,
            k_sbd,
            v_sbd,
            peer_ptrs=peer_ptrs,
            peer_offsets=peer_offsets,
            task_table_p2p=plan.dit_2cta_p2p_table_dev,
            total_clusters=plan.dit_2cta_p2p_total_clusters,
            pad_end=main_pad_end,
            flags=flags_a,
            certified=certified,
            head_shifts=head_shifts,
            use_polynomial=use_polynomial,
            early_exit=early_exit,
            block_idx=block_idx,
            inline_exact=inline_exact,
            workspace=ws,
        )
        if use_r5_tail:
            assert plan.dit_2cta_tail_meta_dev is not None
            launch_dit_attn_tail_p2p(
                q_rag,
                k_sbd,
                v_sbd,
                tail_meta_dev=plan.dit_2cta_tail_meta_dev,
                num_tasks=plan.dit_2cta_tail_num_tasks,
                stride_qm=int(q_rag.stride(0)),
                stride_qh=D,
                stride_kn=int(k_sbd.stride(0)),
                stride_kh=int(k_sbd.stride(1)),
                stride_vn=int(v_sbd.stride(0)),
                stride_vh=int(v_sbd.stride(1)),
                s_main=s_main,
                eff_q=s_kv,
                eff_k=s_kv,
                pad_end=int(pad_end),
                peer_ptrs=peer_ptrs,
                peer_offsets=peer_offsets,
                total_heads=plan.num_heads,
            )


_DEFAULT_CACHE = H3DitAttnCuteCache()


def get_default_dit_attn_cute_cache() -> H3DitAttnCuteCache:
    return _DEFAULT_CACHE


def cleanup_dit_attn_cute_caches() -> None:
    """Release per-device 2-CTA attention scratch workspaces (called from pipeline cleanup)."""
    _DEFAULT_CACHE.cleanup()


@torch.library.custom_op("trtllm::minimax_h3_v2_dit_attn_cute_u8", mutates_args=())
def _h3_dit_attn_cute_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    valid_seq_len: int = -1,
) -> torch.Tensor:
    eff_valid = None if valid_seq_len < 0 else int(valid_seq_len)
    return _DEFAULT_CACHE.forward(q, k, v, valid_seq_len=eff_valid)


@_h3_dit_attn_cute_op.register_fake
def _h3_dit_attn_cute_op_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    valid_seq_len: int = -1,
) -> torch.Tensor:
    del k, v, valid_seq_len
    return torch.empty_like(q)


def minimax_h3_v2_dit_attn_cute(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    valid_seq_len: int | None = None,
) -> torch.Tensor:
    """Opaque TorchDynamo-safe entry point for dense H3 2-CTA CuTe-DSL attention."""
    eff_valid = -1 if valid_seq_len is None else int(valid_seq_len)
    return _h3_dit_attn_cute_op(q, k, v, eff_valid)


__all__ = [
    "CLUSTER_M",
    "D",
    "MIN_DISPATCH_SEQ_LEN",
    "PAIR_M",
    "SCALE",
    "DitAttnWorkspace",
    "H3DitAttnCute",
    "H3DitAttnCuteCache",
    "apart_adds_a_round",
    "can_dispatch",
    "cleanup_dit_attn_cute_caches",
    "dit_attn_cute_available",
    "get_compile_stats",
    "get_default_dit_attn_cute_cache",
    "h3_dit_attn_cute",
    "pr24441_2cta_attn_enabled",
    "pr24441_adaptive_shift_enabled",
    "pr24441_ce_overlap_enabled",
    "pr24441_ce_tail_heads",
    "pr24441_early_exit_enabled",
    "pr24441_fused_qk_norm_enabled",
    "pr24441_prewarm_enabled",
    "pr24441_runtime_weight_shift_enabled",
    "pr24441_shared_certify_enabled",
    "pr24441_tail_split_mode",
    "r4_attn_p2p_epilogue_enabled",
    "r4_ce_sm_self_copy_enabled",
    "r4_ce_split_heads",
    "r4_fused_qk_norm_v2_enabled",
    "r4_persistent_pass1_enabled",
    "r5_pass2_diag_enabled",
    "r5_tail_split_enabled",
    "r5_tail_split_main_rows",
    "reset_compile_stats",
    "resolve_ce_tail_heads",
    "should_use_last_head_apart",
    "tail_split_rows",
]
