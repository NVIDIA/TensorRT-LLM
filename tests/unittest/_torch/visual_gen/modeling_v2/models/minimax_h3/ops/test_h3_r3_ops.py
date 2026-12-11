# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for MiniMax-H3 Round-3 energy & overlap optimizations."""

from __future__ import annotations

import ast
import inspect
import math
from pathlib import Path

import pytest
import torch

from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3 import pipeline as pipeline_mod
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.kernels import (
    ffn_swiglu_cute_u8 as ffn_u8_mod,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.kernels import (
    qkv_qk_rope_p2p_cute as qkv_p2p_mod,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.kernels import (
    ulysses_p2p_scatter as scatter_mod,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops import linear as ops_linear
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops.ulysses_qkv import (
    h3_ulysses_p2p_out,
)

pytestmark = pytest.mark.cpu_only


def test_to_out_tunable_tactic_signature_and_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify to_out tunable helper bounds checks, CPU no-op safety, and CSV registration."""
    assert ops_linear.h3_to_out_params_signature(4720) == "tn_5376_4720_7168_ld_7168_7168_5376"
    assert ops_linear.h3_to_out_params_signature(4727) == "tn_5376_4727_7168_ld_7168_7168_5376"
    assert ops_linear.H3_TO_OUT_DEFAULT_TACTIC == ops_linear.H3_TO_OUT_TACTIC_TILE_511

    # Out-of-range M values always return False immediately.
    assert not ops_linear.register_h3_to_out_tunable_tactic(512)
    assert not ops_linear.register_h3_to_out_tunable_tactic(16384)

    # On CPU (no CUDA), in-range M returns False cleanly without side effects.
    monkeypatch.setattr(ops_linear, "_REGISTERED_TO_OUT_ROWS", set())
    monkeypatch.setattr(ops_linear, "_TUNABLE_UNAVAILABLE", False)
    assert not ops_linear.register_h3_to_out_tunable_tactic(4720)

    # Mock SM100 CUDA + torch.cuda.tunable to verify exact call order, CSV format, and caching.
    calls: list[tuple[str, object]] = []
    loaded_csvs: list[str] = []

    class _FakeTunable:
        def tuning_enable(self, val: bool) -> None:
            calls.append(("tuning_enable", val))

        def enable(self, val: bool) -> None:
            calls.append(("enable", val))

        def set_filename(self, filename: str, insert_device_ordinal: bool = False) -> None:
            calls.append(("set_filename", (filename, insert_device_ordinal)))

        def get_results(self) -> tuple:
            calls.append(("get_results", None))
            return ()

        def get_validators(self) -> tuple[tuple[str, str], ...]:
            return (
                ("PT_VERSION", "2.10.0"),
                ("CUBLASLT_VERSION", "130400"),
                ("CUDA_DEVICE", "10.0:NVIDIA GB200"),
            )

        def read_file(self, filename: str) -> bool:
            loaded_csvs.append(Path(filename).read_text(encoding="utf-8"))
            calls.append(("read_file", filename))
            return True

    fake_tun = _FakeTunable()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(ops_linear, "get_sm_version", lambda: 100)
    monkeypatch.setattr(torch.cuda, "tunable", fake_tun, raising=False)

    assert ops_linear.register_h3_to_out_tunable_tactic(4720) is True
    assert len(loaded_csvs) == 1
    lines = loaded_csvs[0].strip().splitlines()
    assert lines[:3] == [
        "Validator,PT_VERSION,2.10.0",
        "Validator,CUBLASLT_VERSION,130400",
        "Validator,CUDA_DEVICE,10.0:NVIDIA GB200",
    ]
    assert lines[3] == (
        "GemmTunableOp_BFloat16_TN,tn_5376_4720_7168_ld_7168_7168_5376,"
        f"{ops_linear.H3_TO_OUT_TACTIC_TILE_511},0.1"
    )
    # tuning_enable(False) must precede enable(True), and set_filename must precede get_results
    # so stale tunableop_results*.csv files in CWD can never shadow our pinned tactic.
    assert calls[0] == ("tuning_enable", False)
    assert calls[1] == ("enable", True)
    assert calls[2][0] == "set_filename" and calls[2][1][1] is False
    assert calls[3][0] == "read_file"
    assert calls[4] == ("get_results", None)
    # Temp CSV must have been deleted.
    assert not Path(str(calls[3][1])).exists()

    # Cached M=4720 hits set cache without re-reading CSV.
    assert ops_linear.register_h3_to_out_tunable_tactic(4720) is True
    assert len(loaded_csvs) == 1

    # Distinct dynamic M=4727 registers cleanly on first sight.
    assert ops_linear.register_h3_to_out_tunable_tactic(4727) is True
    assert len(loaded_csvs) == 2
    assert "tn_5376_4727_7168_ld_7168_7168_5376" in loaded_csvs[1]


def test_qkv_p2p_fullm_stride11_bijection() -> None:
    """Verify QKV P2P full-M sweep threshold and coprime N_TILE_STRIDE=11 bijection."""
    assert qkv_p2p_mod.FULL_M_MAX_SEQ_LEN == 5120
    assert qkv_p2p_mod.P2P_GROUP_M == 8
    assert qkv_p2p_mod.N_TILE_STRIDE == 11
    n_tiles_per_region = 28
    num_n_tiles = 84
    assert math.gcd(qkv_p2p_mod.N_TILE_STRIDE, n_tiles_per_region) == 1

    # Verify tile coordinate swizzle visits every (m_c, n_t) tile exactly once for both
    # full-M (seq_len=4720 <= 5120) and banded fallback (seq_len=6400 > 5120).
    for seq_len in (4720, 4727, 6400):
        num_m_clusters = (seq_len + 255) // 256
        eff_group_m = (
            num_m_clusters if seq_len <= qkv_p2p_mod.FULL_M_MAX_SEQ_LEN else qkv_p2p_mod.P2P_GROUP_M
        )
        for me_rank in range(8):
            shift_nl = (me_rank * qkv_p2p_mod.HEADS_PER_RANK + 1) // 2
            visited = set()
            total = num_m_clusters * num_n_tiles
            for tile in range(total):
                tiles_per_group = eff_group_m * num_n_tiles
                g = tile // tiles_per_group
                first_m = g * eff_group_m
                gm = min(num_m_clusters - first_m, eff_group_m)
                r = tile - g * tiles_per_group
                m_c = first_m + r % gm
                n_raw = r // gm
                region = n_raw // n_tiles_per_region
                nl_raw = n_raw - region * n_tiles_per_region
                nl = (
                    nl_raw * qkv_p2p_mod.N_TILE_STRIDE + shift_nl + g * qkv_p2p_mod.HEADS_PER_RANK
                ) % n_tiles_per_region
                n_t = region * n_tiles_per_region + nl
                visited.add((m_c, n_t))
            assert len(visited) == total


def test_ffn_swiglu_u8_tail_l2_cols_contract() -> None:
    """Verify FFN SwiGLU U8 pins SHORT_COLS=4 and TAIL_L2_COLS=42 with EVICT_NORMAL tail stores."""
    assert ffn_u8_mod.TAIL_L2_COLS == 42
    assert ffn_u8_mod.BANDED_THRESHOLD == 5120
    assert not hasattr(ffn_u8_mod, "configure_ffn_u8")
    src = inspect.getsource(ffn_u8_mod)
    assert "SHORT_COLS = 4" in src
    assert "EVICT_NORMAL = 0x1000000000000000" in src
    assert "col_tile >= N_TILES - TAIL_L2_COLS" in src


def test_ulysses_p2p_out_cute_m4_bank_conflict_free_and_clean() -> None:
    """Verify cute_pf_m4_v8_cs constants, 0-way SMEM bank conflicts, and stripped probe API."""
    assert scatter_mod._CUTE_OUT_BLOCK_M == 4
    assert scatter_mod._CUTE_OUT_SMEM_U32S == 1792  # 7,168 B = 7 KB
    assert scatter_mod._CUTE_OUT_THREADS == 224
    assert scatter_mod.ulysses_p2p_out_cute_available() is False
    assert not hasattr(scatter_mod, "configure_ulysses_out_scatter")

    # Verify 0-way bank conflicts for st.shared.v4.u32 (load phase: 7 warps x 32 lanes)
    # and ld.shared.v4.u32 (store phase: 224 threads = 7 warps).
    # Each 128-bit (16 B = 4 banks) access across 8 threads (quarter-warp) must cover 32 distinct banks.
    for warp_id in range(7):
        for q in range(4):
            banks_lo: set[int] = set()
            banks_hi: set[int] = set()
            for lane in range(q * 8, (q + 1) * 8):
                r_in = lane // 8
                c32 = lane - r_in * 8
                flip = c32 // 4
                c16_lo = c32 * 2 + flip
                c16_hi = c32 * 2 + (1 - flip)
                addr_lo = r_in * 1792 + warp_id * 256 + c16_lo * 16
                addr_hi = r_in * 1792 + warp_id * 256 + c16_hi * 16
                for b in range(4):
                    banks_lo.add(((addr_lo // 4) + b) % 32)
                    banks_hi.add(((addr_hi // 4) + b) % 32)
            assert len(banks_lo) == 32
            assert len(banks_hi) == 32

    for q in range(28):  # 224 / 8 = 28 quarter-warps
        banks_lo = set()
        banks_hi = set()
        for tidx in range(q * 8, (q + 1) * 8):
            r_out = tidx // 56
            col32 = tidx - r_out * 56
            h_out = col32 // 8
            c32 = col32 - h_out * 8
            flip = c32 // 4
            c16_lo = c32 * 2 + flip
            c16_hi = c32 * 2 + (1 - flip)
            addr_lo = r_out * 1792 + h_out * 256 + c16_lo * 16
            addr_hi = r_out * 1792 + h_out * 256 + c16_hi * 16
            for b in range(4):
                banks_lo.add(((addr_lo // 4) + b) % 32)
                banks_hi.add(((addr_hi // 4) + b) % 32)
        assert len(banks_lo) == 32
        assert len(banks_hi) == 32

    # Verify collective reference on HND & NHD with trailing zero-padding (S=47, world=8, M=6).
    gen = torch.Generator().manual_seed(7)
    per_rank_hnd = [
        torch.randn((1, 7, 47, 128), generator=gen, dtype=torch.bfloat16) for _ in range(8)
    ]
    per_rank_nhd = [t.transpose(1, 2).contiguous() for t in per_rank_hnd]
    for r in range(8):
        out_hnd = h3_ulysses_p2p_out.reference(per_rank_hnd, r, heads_first=True, local_rows=6)
        out_nhd = h3_ulysses_p2p_out.reference(per_rank_nhd, r, heads_first=False, local_rows=6)
        assert out_hnd.shape == (1, 6, 56, 128)
        torch.testing.assert_close(out_hnd, out_nhd, rtol=0, atol=0)
        if r == 7:
            assert torch.count_nonzero(out_hnd[:, 5, :, :]) == 0


def test_pipeline_t2va_pre_denoise_overlap_order() -> None:
    """Verify pipeline.py builds T2VA sharded_plan before _finish_async_cpu_latents."""
    src = inspect.getsource(pipeline_mod)
    tree = ast.parse(src)
    assert isinstance(tree, ast.Module)
    assert "register_h3_to_out_tunable_tactic" in src
    idx_early = src.index(
        "and condition_rows == 0\n                    and audio_condition_rows == 0"
    )
    idx_finish = src.index("self._finish_async_cpu_latents(latents_future)")
    idx_late = src.index("and sharded_plan is None")
    assert idx_early < idx_finish < idx_late


def test_flashinfer_cute_sdpa_opwrapper_and_dense_attention_cpu() -> None:
    """Verify H3FlashInferCuteDslSdpa OpWrapper contract, CPU guards, reference, and NHD routing."""
    from tensorrt_llm._torch.modeling_v2.catalog._op import OpWrapper
    from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig
    from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.attention import KeyPadding
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.dense_attention import (
        H3DenseAttention,
        key_padding,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.sequence_sharder import (
        _compute_dit_padding_metadata,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops.qkv_qk_rope import (
        h3_qkv_qk_norm_rope_p2p,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops.sdpa import (
        H3FlashInferCuteDslSdpa,
        cleanup_flashinfer_cute_sdpa_caches,
        h3_flashinfer_cute_dsl_sdpa,
    )
    from tensorrt_llm.visual_gen.args import AttentionConfig

    assert isinstance(h3_flashinfer_cute_dsl_sdpa, OpWrapper)
    assert isinstance(h3_flashinfer_cute_dsl_sdpa, H3FlashInferCuteDslSdpa)
    assert h3_flashinfer_cute_dsl_sdpa.ARCHS and h3_flashinfer_cute_dsl_sdpa.CELLS
    assert vars(h3_flashinfer_cute_dsl_sdpa) == {}

    # CPU tensors must fail can_use cleanly; reference matches FP32 SDPA on NHD.
    gen = torch.Generator().manual_seed(41)
    q = torch.randn((1, 72, 7, 128), generator=gen, dtype=torch.bfloat16)
    k = torch.randn((1, 72, 7, 128), generator=gen, dtype=torch.bfloat16)
    v = torch.randn((1, 72, 7, 128), generator=gen, dtype=torch.bfloat16)
    scale = 128**-0.5
    assert not h3_flashinfer_cute_dsl_sdpa.can_use(q, k, v)
    ref = h3_flashinfer_cute_dsl_sdpa.reference(q, k, v, scale)
    exp = (
        torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2).float(),
            k.transpose(1, 2).float(),
            v.transpose(1, 2).float(),
            scale=scale,
        )
        .transpose(1, 2)
        .to(torch.bfloat16)
    )
    assert ref.shape == q.shape and ref.dtype == torch.bfloat16
    torch.testing.assert_close(ref, exp, rtol=0, atol=0)
    cleanup_flashinfer_cute_sdpa_caches()

    # Unquantized FLASHINFER uses KeyPadding.MASK, heads_first=False (NHD), supports_return_unpadded=True.
    attn_cfg = AttentionConfig(backend="FLASHINFER")
    assert key_padding(attn_cfg) == KeyPadding.MASK
    cfg = DiffusionModelConfig(attention=attn_cfg, attention_metadata_state={})
    attn = H3DenseAttention(
        cfg, "FLASHINFER", num_heads=7, head_dim=128, layer_idx=0, sparse_params=None
    )
    assert attn.backend == "FLASHINFER"
    assert attn.heads_first is False
    assert attn.supports_return_unpadded is True
    assert attn.runner is None

    # Trailing valid_seq_len trimming + return_unpadded + valid_seq_len=0 + masked token_refiner (S=47).
    q_s = torch.randn((1, 16, 4, 16), generator=gen, dtype=torch.float32)
    k_s = torch.randn((1, 16, 4, 16), generator=gen, dtype=torch.float32)
    v_s = torch.randn((1, 16, 4, 16), generator=gen, dtype=torch.float32)
    v_s[:, 11:, :, :] = 1e4  # Poison trailing padded rows.
    out_unpad = attn.forward(
        q_s, k_s, v_s, valid_seq_len=11, discard_padded_queries=True, return_unpadded=True
    )
    out_pad = attn.forward(
        q_s, k_s, v_s, valid_seq_len=11, discard_padded_queries=True, return_unpadded=False
    )
    assert out_unpad.shape == (1, 11, 4, 16)
    assert out_pad.shape == (1, 16, 4, 16)
    torch.testing.assert_close(out_pad[:, :11], out_unpad, rtol=0, atol=0)
    assert torch.count_nonzero(out_pad[:, 11:]) == 0

    out_zero = attn.forward(
        q_s, k_s, v_s, valid_seq_len=0, discard_padded_queries=True, return_unpadded=True
    )
    assert out_zero.shape == (1, 0, 4, 16)

    # Masked token_refiner S=47 (padded to 48) matches trimmed SDPA on valid tokens.
    q_ref = torch.randn((1, 48, 4, 16), generator=gen, dtype=torch.float32)
    k_ref = torch.randn((1, 48, 4, 16), generator=gen, dtype=torch.float32)
    v_ref = torch.randn((1, 48, 4, 16), generator=gen, dtype=torch.float32)
    mask_ref = torch.arange(48).unsqueeze(0) < 47
    out_ref_masked = attn.forward(q_ref, k_ref, v_ref, key_padding_mask=mask_ref)
    out_ref_trim = attn.forward(
        q_ref, k_ref, v_ref, valid_seq_len=47, discard_padded_queries=True, return_unpadded=True
    )
    torch.testing.assert_close(out_ref_masked[:, :47], out_ref_trim, rtol=1e-5, atol=1e-5)

    # sequence_sharder trailing pad -> valid_seq_len, interior pad -> key_padding_mask on FLASHINFER.
    tags_trail = torch.tensor([0, 0, 1, -1], dtype=torch.long)
    kpm_t, vsl_t = _compute_dit_padding_metadata(
        4, 0, tags_trail, tags_trail, 1, "FLASHINFER", True, False
    )
    assert kpm_t is None and vsl_t == 3
    tags_int = torch.tensor([0, -1, 1, 1], dtype=torch.long)
    kpm_i, vsl_i = _compute_dit_padding_metadata(
        4, 0, tags_int, tags_int, 1, "FLASHINFER", True, False
    )
    assert kpm_i is not None and vsl_i is None

    # QKV P2P collective reference heads_first=False (NHD) matches heads_first=True (BHSD) transposed.
    w_qkv = torch.randn((21504, 5376), generator=gen, dtype=torch.bfloat16) * (5376**-0.5)
    wq = torch.ones((128,), dtype=torch.bfloat16)
    wk = torch.ones((128,), dtype=torch.bfloat16)
    cos1 = torch.ones((1, 96), dtype=torch.float32)
    sin1 = torch.zeros((1, 96), dtype=torch.float32)
    per_rank = [
        (torch.randn((1, 5376), generator=gen, dtype=torch.bfloat16), cos1, sin1) for _ in range(8)
    ]
    out_bhsd = h3_qkv_qk_norm_rope_p2p.reference(per_rank, w_qkv, wq, wk, rank=2, heads_first=True)
    out_nhd = h3_qkv_qk_norm_rope_p2p.reference(per_rank, w_qkv, wq, wk, rank=2, heads_first=False)
    assert out_bhsd.shape == (3, 1, 7, 8, 128)
    assert out_nhd.shape == (3, 1, 8, 7, 128)
    torch.testing.assert_close(out_nhd, out_bhsd.transpose(2, 3).contiguous(), rtol=0, atol=0)

    # pipeline.py cleanup() calls cleanup_flashinfer_cute_sdpa_caches().
    assert "cleanup_flashinfer_cute_sdpa_caches()" in inspect.getsource(pipeline_mod)
