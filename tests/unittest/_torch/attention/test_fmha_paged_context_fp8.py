# SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""Native TRTLLM-Gen prepared context and staged FP8 attention."""

import math
import os
import pathlib
import subprocess
import sys

import pytest
import torch
from utils.util import skip_pre_blackwell, stage_headerless_trtllm_package

from tensorrt_llm._torch.attention.backends.fmha.trtllm_gen_prepared_decode import (
    trtllm_gen_paged_context,
)

pytestmark = skip_pre_blackwell

_TOKENS_PER_PAGE = 64
_HEAD_DIM = 256
# The V descale (scale_out / bmm2_scale) of the calls, not 1 so that its application is checked.
_SCALE_OUT = 0.75
# The FP8 kernel's error against the FP32 reference relative to the output norm (P is rounded to E4M3 for P @ V).
_MAX_REL_ERR = 6e-2


def _run_staged(
    q,
    pool,
    table,
    lengths,
    cu_q,
    cu_kv,
    out,
    scale_bmm1,
    scale_out,
    max_q,
    max_kv,
    stage,
    allow_nvrtc=False,
):
    return trtllm_gen_paged_context(
        q,
        pool,
        table,
        lengths,
        cu_q,
        cu_kv,
        max_q,
        max_kv,
        out,
        causal=True,
        bmm1_scale=scale_bmm1,
        bmm2_scale=scale_out,
        head_dim_per_stage_kv=stage,
        allow_nvrtc=allow_nvrtc,
    )


def _make_case(q_lens, kv_lens, num_heads_q, num_heads_kv, seed=0):
    torch.manual_seed(seed)
    dev = "cuda"
    batch = len(q_lens)
    max_pages = max(math.ceil(n / _TOKENS_PER_PAGE) for n in kv_lens)
    # Separate K and V pages per sequence, shuffled through the pool.
    num_pages = 2 * batch * max_pages
    pool = (torch.randn(num_pages, num_heads_kv, _TOKENS_PER_PAGE, _HEAD_DIM, device=dev) * 0.5).to(
        torch.float8_e4m3fn
    )
    perm = torch.randperm(num_pages, device=dev, dtype=torch.int32)
    block_tables = perm.view(batch, 2, max_pages).contiguous()
    q = (torch.randn(sum(q_lens), num_heads_q, _HEAD_DIM, device=dev) * 0.5).to(torch.float8_e4m3fn)
    seq_lens = torch.tensor(kv_lens, dtype=torch.int32, device=dev)
    cu_q = torch.zeros(batch + 1, dtype=torch.int32, device=dev)
    cu_q[1:] = torch.tensor(q_lens, device=dev).cumsum(0)
    cu_kv = torch.zeros(batch + 1, dtype=torch.int32, device=dev)
    cu_kv[1:] = seq_lens.cumsum(0)
    softmax_scale = 1.0 / math.sqrt(_HEAD_DIM)
    scale_bmm1 = torch.tensor(
        [softmax_scale, softmax_scale * math.log2(math.e)], dtype=torch.float32, device=dev
    )
    return q, pool, block_tables, seq_lens, cu_q, cu_kv, scale_bmm1, softmax_scale


def _reference(q, pool, block_tables, q_lens, kv_lens, softmax_scale):
    num_heads_q, num_heads_kv = q.shape[1], pool.shape[1]
    out = torch.empty(q.shape[0], num_heads_q, _HEAD_DIM, dtype=torch.float32, device=q.device)
    q_start = 0
    for b, (q_len, kv_len) in enumerate(zip(q_lens, kv_lens)):
        pages = math.ceil(kv_len / _TOKENS_PER_PAGE)

        def gather(kind):
            idx = block_tables[b, kind, :pages].long()
            x = pool[idx].float()  # [pages, Hkv, P, D]
            return x.permute(1, 0, 2, 3).reshape(num_heads_kv, -1, _HEAD_DIM)[:, :kv_len]

        k = gather(0).repeat_interleave(num_heads_q // num_heads_kv, 0)
        v = gather(1).repeat_interleave(num_heads_q // num_heads_kv, 0)
        qb = q[q_start : q_start + q_len].float().transpose(0, 1)
        scores = qb @ k.transpose(1, 2) * softmax_scale
        pos_q = torch.arange(kv_len - q_len, kv_len, device=q.device)[:, None]
        pos_k = torch.arange(kv_len, device=q.device)[None, :]
        scores = scores.masked_fill(pos_k > pos_q, float("-inf"))
        out[q_start : q_start + q_len] = (scores.softmax(-1) @ v).transpose(0, 1)
        q_start += q_len
    return out


# The K / V stage is always fixed: SM100 / SM103 run the precompiled stage-256 kernels of cubin/kernelMetaInfoStageKv.h,
# every other stage (and arch) is generated with NVRTC (allow_nvrtc). The V descale (scale_out) is not 1.
@pytest.mark.parametrize("head_dim_per_stage_kv", [128, 256])
@pytest.mark.parametrize(
    "q_lens,kv_lens", [([300, 77], [428, 77]), ([1], [130]), ([1024, 64, 513], [1024, 4160, 600])]
)
def test_fmha_paged_context_fp8(head_dim_per_stage_kv, q_lens, kv_lens):
    num_heads_q, num_heads_kv = 16, 1
    q, pool, block_tables, seq_lens, cu_q, cu_kv, scale_bmm1, softmax_scale = _make_case(
        q_lens, kv_lens, num_heads_q, num_heads_kv
    )
    if len(q_lens) == 2:
        # Only the table rows are active. The lengths can retain graph capacity.
        seq_lens = torch.nn.functional.pad(seq_lens, (0, 6))
        cu_q = torch.nn.functional.pad(cu_q, (0, 6))
        cu_kv = torch.nn.functional.pad(cu_kv, (0, 6))
    out = torch.empty(q.shape[0], num_heads_q * _HEAD_DIM, dtype=torch.bfloat16, device="cuda")
    assert _run_staged(
        q,
        pool,
        block_tables,
        seq_lens,
        cu_q,
        cu_kv,
        out,
        scale_bmm1,
        torch.full((1,), _SCALE_OUT, dtype=torch.float32, device="cuda"),
        max(q_lens),
        max(kv_lens),
        head_dim_per_stage_kv,
        True,
    )
    ref = _reference(q, pool, block_tables, q_lens, kv_lens, softmax_scale) * _SCALE_OUT
    got = out.view(-1, num_heads_q, _HEAD_DIM).float()
    torch.testing.assert_close(got, ref, atol=3e-2, rtol=5e-2)
    # Relative to the output's norm, which a zero output does not meet at long KV (where atol alone would pass it).
    rel = ((got - ref).norm() / ref.norm()).item()
    assert rel < _MAX_REL_ERR, rel


# Every shape of the FP32-reference test, and one with a 5000-token KV.
@pytest.mark.parametrize(
    "q_lens,kv_lens",
    [
        ([700, 129, 64], [2048, 129, 5000]),
        ([300, 77], [428, 77]),
        ([1], [130]),
        ([1024, 64, 513], [1024, 4160, 600]),
    ],
)
def test_fmha_paged_context_fp8_matches_flashinfer(q_lens, kv_lens):
    """The K / V stage size does not change the output bits, and the output matches FlashInfer's prebuilt
    trtllm-gen context kernel up to one BF16 ulp in a few elements (the JIT and prebuilt kernels differ there)."""
    flashinfer = pytest.importorskip("flashinfer")
    num_heads_q, num_heads_kv = 16, 1
    q, pool, block_tables, seq_lens, cu_q, cu_kv, scale_bmm1, softmax_scale = _make_case(
        q_lens, kv_lens, num_heads_q, num_heads_kv, seed=1
    )

    def run_op(head_dim_per_stage_kv):
        out = torch.empty(q.shape[0], num_heads_q * _HEAD_DIM, dtype=torch.bfloat16, device="cuda")
        assert _run_staged(
            q,
            pool,
            block_tables,
            seq_lens,
            cu_q,
            cu_kv,
            out,
            scale_bmm1,
            torch.full((1,), _SCALE_OUT, dtype=torch.float32, device="cuda"),
            max(q_lens),
            max(kv_lens),
            head_dim_per_stage_kv,
            True,
        )
        return out

    # On SM100 / SM103, stage 256 is the precompiled E4 kernel and stage 128 the NVRTC one.
    out = run_op(_HEAD_DIM)
    assert torch.equal(out.view(torch.int16), run_op(_HEAD_DIM // 2).view(torch.int16))
    expected = torch.empty(q.shape[0], num_heads_q, _HEAD_DIM, dtype=torch.bfloat16, device="cuda")
    workspace = torch.zeros(128 << 20, dtype=torch.uint8, device="cuda")
    flashinfer.prefill.trtllm_batch_context_with_kv_cache(
        query=q,
        kv_cache=(pool, pool),
        workspace_buffer=workspace,
        block_tables=block_tables,
        seq_lens=seq_lens,
        max_q_len=max(q_lens),
        max_kv_len=max(kv_lens),
        bmm1_scale=scale_bmm1[:1],
        bmm2_scale=_SCALE_OUT,
        batch_size=len(q_lens),
        cum_seq_lens_q=cu_q,
        cum_seq_lens_kv=cu_kv,
        window_left=-1,
        out=expected,
        kv_layout="HND",
        uses_shared_paged_kv_idx=False,
        causal=True,
    )
    expected = expected.view(-1, num_heads_q * _HEAD_DIM)
    torch.testing.assert_close(out, expected, atol=0.0, rtol=2.0**-7)
    assert (out != expected).sum().item() <= out.numel() * 1e-5


@pytest.mark.parametrize("head_dim_per_stage_kv", [128, 256])
def test_fmha_paged_context_fp8_last_rows_match_full_call(head_dim_per_stage_kv):
    """The op's last-row call (one query row per request against its full KV) gives each request's last output row
    bit for bit as the full context call does."""
    q_lens, kv_lens = [700, 1, 129, 2048], [5000, 130, 129, 2048]
    num_heads_q, num_heads_kv = 16, 1
    q, pool, block_tables, seq_lens, cu_q, cu_kv, scale_bmm1, _ = _make_case(
        q_lens, kv_lens, num_heads_q, num_heads_kv, seed=2
    )

    def run(query, cu, max_q):
        out = torch.empty(
            query.shape[0], num_heads_q * _HEAD_DIM, dtype=torch.bfloat16, device="cuda"
        )
        assert _run_staged(
            query,
            pool,
            block_tables,
            seq_lens,
            cu,
            cu_kv,
            out,
            scale_bmm1,
            torch.ones(1, dtype=torch.float32, device="cuda"),
            max_q,
            max(kv_lens),
            head_dim_per_stage_kv,
            True,
        )
        return out

    last = (cu_q[1:] - 1).long()
    batch = len(q_lens)
    full = run(q, cu_q, max(q_lens))
    last_rows = run(
        q.index_select(0, last), torch.arange(batch + 1, dtype=torch.int32, device="cuda"), 1
    )
    assert torch.equal(last_rows.view(torch.int16), full[last].view(torch.int16))


def _native_context_forward(q_lens, last_rows_only, head_dim_per_stage_kv):
    """One context-only forward of a TRTLLM attention layer (FP8 KV cache, paged context FMHA, BF16 output) over
    fresh requests of ``q_lens`` tokens: (output [tokens, heads * head_dim], the layer's K / V cache)."""
    from tensorrt_llm._torch.attention.backends.interface import AttentionRuntimeFeatures
    from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
    from tensorrt_llm._torch.attention.backends.utils import create_attention
    from tensorrt_llm._torch.metadata import KVCacheParams
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from tensorrt_llm.bindings import DataType
    from tensorrt_llm.bindings.internal.batch_manager import CacheType
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig
    from tensorrt_llm.mapping import Mapping
    from tensorrt_llm.models.modeling_utils import QuantConfig
    from tensorrt_llm.quantization.mode import QuantAlgo

    num_heads, num_seqs = 16, len(q_lens)
    attn = create_attention(
        "TRTLLM",
        layer_idx=0,
        num_heads=num_heads,
        head_dim=_HEAD_DIM,
        num_kv_heads=1,
        quant_config=QuantConfig(kv_cache_quant_algo=QuantAlgo.FP8),
        context_last_rows_only=last_rows_only,
        context_fmha_head_dim_per_stage_kv=head_dim_per_stage_kv,
    )
    request_ids = list(range(num_seqs))
    pages = (max(q_lens) + _TOKENS_PER_PAGE - 1) // _TOKENS_PER_PAGE
    mapping = Mapping(world_size=1, tp_size=1, rank=0)
    manager = KVCacheManagerV2(
        KvCacheConfig(max_tokens=num_seqs * pages * _TOKENS_PER_PAGE),
        CacheType.SELF,
        num_layers=1,
        num_kv_heads=1,
        head_dim=_HEAD_DIM,
        tokens_per_block=_TOKENS_PER_PAGE,
        max_seq_len=pages * _TOKENS_PER_PAGE,
        max_batch_size=num_seqs,
        mapping=mapping,
        dtype=DataType.FP8,
    )
    try:
        manager.add_dummy_requests(request_ids, list(q_lens))
        metadata = TrtllmAttentionMetadata(
            num_contexts=num_seqs,
            kv_cache_params=KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[0] * num_seqs),
            seq_lens=torch.tensor(q_lens, dtype=torch.int),
            max_num_requests=num_seqs,
            max_num_tokens=sum(q_lens),
            kv_cache_manager=manager,
            request_ids=request_ids,
            prompt_lens=list(q_lens),
            mapping=mapping,
            runtime_features=AttentionRuntimeFeatures(chunked_prefill=True),
        )
        metadata.prepare()
        assert metadata.use_paged_context_fmha
        buffers = manager.get_buffers(0, kv_layout="HND")
        assert buffers is not None
        # The forward writes only the requests' tokens; zero the rest of the pool so the caches compare by them.
        buffers.zero_()
        g = torch.Generator(device="cuda").manual_seed(5)
        qkv = torch.randn(sum(q_lens), (num_heads + 2) * _HEAD_DIM, generator=g, device="cuda").to(
            torch.bfloat16
        )
        with (
            torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof,
            torch.no_grad(),
        ):
            out = attn.forward(qkv, None, None, metadata)
            torch.cuda.synchronize()
        # Without an output scaling factor the backend returns the output alone.
        assert isinstance(out, torch.Tensor)
        names = {e.key for e in prof.key_averages()}
        assert any(n.endswith("ContextStageKv256E4") for n in names) == bool(
            head_dim_per_stage_kv
        ), names
        cache = buffers.clone()
    finally:
        manager.shutdown()
    return out.view(sum(q_lens), -1), cache


@pytest.mark.skipif(
    torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
    reason="stage-256 cubins exist for SM100 / SM103",
)
@pytest.mark.parametrize("head_dim_per_stage_kv", [0, _HEAD_DIM], ids=["unstaged", "stage256"])
def test_native_context_last_rows_only(head_dim_per_stage_kv):
    """The native context attention with context_last_rows_only: in a context-only step each request's last output
    row matches the full call's, the other rows are zero, and every row's K / V is still written."""
    q_lens = [700, 1, 129, 64]
    full, full_cache = _native_context_forward(q_lens, False, head_dim_per_stage_kv)
    last_only, last_cache = _native_context_forward(q_lens, True, head_dim_per_stage_kv)
    last = torch.tensor(q_lens, device="cuda").cumsum(0) - 1
    others = torch.ones(sum(q_lens), dtype=torch.bool, device="cuda")
    others[last] = False
    assert torch.equal(last_cache.view(torch.uint8), full_cache.view(torch.uint8))
    assert bool((last_only[others] == 0).all())
    torch.testing.assert_close(last_only[last], full[last], atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(
    torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
    reason="stage-256 cubins exist for SM100 / SM103",
)
def test_fmha_paged_context_fp8_stage256_runs_precompiled_kernel():
    """A stage-256 call runs the precompiled E4 kernel instead of generating one."""
    q_lens, kv_lens = [300, 77], [428, 77]
    num_heads_q, num_heads_kv = 16, 1
    q, pool, block_tables, seq_lens, cu_q, cu_kv, scale_bmm1, _ = _make_case(
        q_lens, kv_lens, num_heads_q, num_heads_kv
    )
    out = torch.empty(q.shape[0], num_heads_q * _HEAD_DIM, dtype=torch.bfloat16, device="cuda")
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        assert _run_staged(
            q,
            pool,
            block_tables,
            seq_lens,
            cu_q,
            cu_kv,
            out,
            scale_bmm1,
            torch.ones(1, dtype=torch.float32, device="cuda"),
            max(q_lens),
            max(kv_lens),
            _HEAD_DIM,
        )
        torch.cuda.synchronize()
    names = {e.key for e in prof.key_averages()}
    assert any(n.endswith("ContextStageKv256E4") for n in names), names


@pytest.mark.skipif(
    torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
    reason="stage-256 cubins exist for SM100 / SM103",
)
def test_fmha_paged_context_fp8_precompiled_without_jit_headers(tmp_path):
    """Precompiled FMHA runs without JIT headers or pip when JIT disk cache is off."""
    shadow_site, shadow_pkg, check_env = stage_headerless_trtllm_package(tmp_path)
    tests_unittest_dir = pathlib.Path(__file__).resolve().parents[2]

    expected_missing = str(shadow_pkg / "include" / "trtllm_gen_kernels" / "fmha")
    check_code = (
        "import pathlib, sys, torch, tensorrt_llm\n"
        "shadow_pkg = pathlib.Path(sys.argv[1]).resolve()\n"
        "expected_missing = sys.argv[2]\n"
        "assert pathlib.Path(tensorrt_llm.__file__).parent.resolve() == shadow_pkg\n"
        "from _torch.attention.test_fmha_paged_context_fp8 import _HEAD_DIM, _make_case, _run_staged\n"
        "q_lens, kv_lens = [300, 77], [428, 77]\n"
        "num_heads_q, num_heads_kv = 16, 1\n"
        "q, pool, block_tables, seq_lens, cu_q, cu_kv, scale_bmm1, _ = _make_case(\n"
        "    q_lens, kv_lens, num_heads_q, num_heads_kv\n"
        ")\n"
        "scale_out = torch.ones(1, dtype=torch.float32, device='cuda')\n"
        "out = torch.full(\n"
        "    (q.shape[0], num_heads_q * _HEAD_DIM), 7.0, dtype=torch.bfloat16, device='cuda'\n"
        ")\n"
        "assert _run_staged(\n"
        "    q, pool, block_tables, seq_lens, cu_q, cu_kv, out, scale_bmm1, scale_out,\n"
        "    max(q_lens), max(kv_lens), _HEAD_DIM,\n"
        ")\n"
        "torch.cuda.synchronize()\n"
        "assert torch.isfinite(out).all() and not (out == 7.0).all()\n"
        "try:\n"
        "    _run_staged(\n"
        "        q, pool, block_tables, seq_lens, cu_q, cu_kv, out, scale_bmm1, scale_out,\n"
        "        max(q_lens), max(kv_lens), 128, True,\n"
        "    )\n"
        "except RuntimeError as exc:\n"
        "    msg = str(exc)\n"
        "    assert 'FMHA NVRTC kernel headers (KernelParams.h, KernelParamsDecl.h) not found' in msg, msg\n"
        "    assert expected_missing in msg, msg\n"
        "else:\n"
        "    raise AssertionError('Expected RuntimeError on NVRTC path when FMHA headers are absent')\n"
    )
    py_paths = [str(shadow_site), str(tests_unittest_dir)]
    existing_py_path = check_env.get("PYTHONPATH", "")
    if existing_py_path:
        py_paths.extend(
            entry for entry in existing_py_path.split(os.pathsep) if entry and entry not in py_paths
        )
    check_env["PYTHONPATH"] = os.pathsep.join(py_paths)
    check_env["TRTLLM_TG_JIT_CACHE_ENABLE"] = "0"
    check_res = subprocess.run(
        [sys.executable, "-c", check_code, str(shadow_pkg), expected_missing],
        capture_output=True,
        text=True,
        cwd=str(shadow_site),
        env=check_env,
        timeout=300,
    )
    assert check_res.returncode == 0, check_res.stdout + check_res.stderr


@pytest.mark.skipif(
    torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
    reason="stage-256 cubins exist for SM100 / SM103",
)
def test_fmha_paged_context_fp8_precompiled_suppresses_autotuner_stdout(tmp_path):
    """Precompiled FMHA runs in a fresh process must not emit FmhaAutoTuner INFO lines to stdout."""
    tests_unittest_dir = pathlib.Path(__file__).resolve().parents[2]
    check_code = (
        "import torch, tensorrt_llm\n"
        "from _torch.attention.test_fmha_paged_context_fp8 import (\n"
        "    _HEAD_DIM, _MAX_REL_ERR, _SCALE_OUT, _make_case, _reference, _run_staged,\n"
        ")\n"
        "q_lens, kv_lens = [300, 77], [428, 77]\n"
        "num_heads_q, num_heads_kv = 16, 1\n"
        "q, pool, block_tables, seq_lens, cu_q, cu_kv, scale_bmm1, softmax_scale = _make_case(\n"
        "    q_lens, kv_lens, num_heads_q, num_heads_kv\n"
        ")\n"
        "out = torch.empty(\n"
        "    q.shape[0], num_heads_q * _HEAD_DIM, dtype=torch.bfloat16, device='cuda'\n"
        ")\n"
        "assert _run_staged(\n"
        "    q, pool, block_tables, seq_lens, cu_q, cu_kv, out, scale_bmm1,\n"
        "    torch.full((1,), _SCALE_OUT, dtype=torch.float32, device='cuda'),\n"
        "    max(q_lens), max(kv_lens), _HEAD_DIM,\n"
        ")\n"
        "torch.cuda.synchronize()\n"
        "ref = _reference(q, pool, block_tables, q_lens, kv_lens, softmax_scale) * _SCALE_OUT\n"
        "got = out.view(-1, num_heads_q, _HEAD_DIM).float()\n"
        "assert ((got - ref).norm() / ref.norm()).item() < _MAX_REL_ERR\n"
        "print('FMHA_CUBIN_OK')\n"
    )
    check_env = os.environ.copy()
    py_paths = [str(tests_unittest_dir)]
    existing_py_path = check_env.get("PYTHONPATH", "")
    if existing_py_path:
        py_paths.extend(
            entry for entry in existing_py_path.split(os.pathsep) if entry and entry not in py_paths
        )
    check_env["PYTHONPATH"] = os.pathsep.join(py_paths)
    check_res = subprocess.run(
        [sys.executable, "-c", check_code],
        capture_output=True,
        text=True,
        cwd=str(tmp_path),
        env=check_env,
        timeout=120,
    )
    assert check_res.returncode == 0, check_res.stdout + check_res.stderr
    assert "FMHA_CUBIN_OK" in check_res.stdout, check_res.stdout
    assert "[FmhaAutoTuner.cpp:" not in check_res.stdout, check_res.stdout


@pytest.mark.skipif(
    torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
    reason="stage-256 cubins exist for SM100 / SM103",
)
@pytest.mark.parametrize(
    "tokens_per_page,head_dim_per_stage_kv,ran",
    [(_TOKENS_PER_PAGE, _HEAD_DIM, True), (32, _HEAD_DIM, False), (_TOKENS_PER_PAGE, 128, False)],
)
def test_fmha_paged_context_fp8_declines_without_a_precompiled_kernel(
    tokens_per_page, head_dim_per_stage_kv, ran
):
    """Without allow_nvrtc the op runs only a precompiled kernel: for a call whose selected kernel has none (another
    page size or stage) it returns False and writes nothing, and the caller runs another kernel."""
    q_lens, kv_lens = [300, 77], [428, 77]
    num_heads_q, num_heads_kv = 16, 1
    q, pool, block_tables, seq_lens, cu_q, cu_kv, scale_bmm1, _ = _make_case(
        q_lens, kv_lens, num_heads_q, num_heads_kv
    )
    # The same KV bytes in pages of tokens_per_page tokens.
    pages_per_page = _TOKENS_PER_PAGE // tokens_per_page
    pool = pool.view(pool.shape[0], num_heads_kv, pages_per_page, tokens_per_page, _HEAD_DIM)
    pool = pool.permute(0, 2, 1, 3, 4).reshape(-1, num_heads_kv, tokens_per_page, _HEAD_DIM)
    block_tables = (
        block_tables[..., None] * pages_per_page
        + torch.arange(pages_per_page, dtype=torch.int32, device="cuda")
    ).flatten(2)
    out = torch.full(
        (q.shape[0], num_heads_q * _HEAD_DIM), 7.0, dtype=torch.bfloat16, device="cuda"
    )
    assert (
        _run_staged(
            q,
            pool.contiguous(),
            block_tables.contiguous(),
            seq_lens,
            cu_q,
            cu_kv,
            out,
            scale_bmm1,
            torch.ones(1, dtype=torch.float32, device="cuda"),
            max(q_lens),
            max(kv_lens),
            head_dim_per_stage_kv,
        )
        is ran
    )
    torch.cuda.synchronize()
    assert bool((out == 7.0).all()) is not ran


def test_prepared_context_misaligned_query():
    """A contiguous BF16 query can start two bytes past an aligned allocation."""
    rng = torch.Generator(device="cuda").manual_seed(42)
    storage = torch.randn(1 + 32 * 4 * 128, dtype=torch.bfloat16, device="cuda", generator=rng)
    query = storage[1:].view(32, 4, 128)
    assert query.is_contiguous() and query.data_ptr() % 16 != 0
    pool = torch.randn(2, 1, 32, 128, dtype=query.dtype, device="cuda", generator=rng)
    original = pool.clone()
    table = torch.tensor([[[0], [1]]], dtype=torch.int32, device="cuda")
    cu = torch.tensor([0, 32], dtype=torch.int32, device="cuda")

    def run(q):
        out = torch.empty_like(q)
        assert trtllm_gen_paged_context(q, pool, table, cu[1:], cu, cu, 32, 32, out, causal=True)
        return out

    expected = run(query.clone())
    torch.testing.assert_close(run(query), expected, atol=0, rtol=0)
    torch.testing.assert_close(pool, original, atol=0, rtol=0)


def test_prepared_context_native_contract(monkeypatch):
    """Direct probes and launches must agree on options the prepared entry cannot honor."""
    from dataclasses import replace

    from tensorrt_llm._torch.attention.backends.fmha.trtllm_gen import TrtllmGenFmha
    from tensorrt_llm.bindings.internal import thop
    from tensorrt_llm.quantization.mode import QuantMode

    q, pool, table, seq, _, _, scale, _ = _make_case([1, 1], [129, 1], 16, 1)
    cu_q = torch.tensor([0, 2, 2], device="cuda", dtype=torch.int32)
    cu_kv = torch.tensor([0, 129, 130], device="cuda", dtype=torch.int32)
    out = torch.full_like(q, 7, dtype=torch.bfloat16)
    captured = []
    monkeypatch.setattr(TrtllmGenFmha, "run_context", lambda self, p: captured.append(p))

    def prepare(lengths, cq, ck):
        return _run_staged(
            q,
            pool,
            table,
            lengths,
            cq,
            ck,
            out,
            scale,
            torch.ones(1, device="cuda"),
            2,
            129,
            _HEAD_DIM,
            True,
        )

    with pytest.raises(ValueError, match="KV length"):
        prepare(seq[:1], cu_q, cu_kv)
    for cq, ck in ((cu_q[:2], cu_kv), (cu_q, cu_kv[:2])):
        with pytest.raises(ValueError, match="Cumulative"):
            prepare(seq, cq, ck)
    assert prepare(seq, cu_q, cu_kv)
    (params,) = captured
    cases = [
        (replace(params, query_input=q.bfloat16()), "E4M3"),
        (replace(params, attn=replace(params.attn, quant_mode=QuantMode.NVFP4_KV_CACHE)), "NVFP4"),
        (
            replace(params, fwd=replace(params.fwd, attention_sinks=torch.ones(16, device="cuda"))),
            "sinks",
        ),
        (
            replace(
                params,
                fwd=replace(
                    params.fwd, variable_window_token_starts=seq, variable_window_token_ends=seq
                ),
            ),
            "window",
        ),
        (replace(params, attn=replace(params.attn, context_last_rows_only=True)), "last-row"),
    ]
    for stage in (0, _HEAD_DIM):
        for chunk in (32, 128):
            layer = replace(
                params.attn, attention_chunk_size=chunk, context_fmha_head_dim_per_stage_kv=stage
            )
            cases.append((replace(params, attn=layer), "chunked"))
    for invalid, message in cases:
        for probe, launch in (
            (thop.fallback_is_supported, thop.run_context),
            (thop.trtllm_gen_is_supported, thop.trtllm_gen_run_context),
        ):
            assert not probe(invalid, False)
            with pytest.raises(RuntimeError, match=message):
                launch(invalid)
    assert (out == 7).all()


def test_fmha_paged_context_fp8_needs_a_fixed_stage():
    q, pool, block_tables, seq_lens, cu_q, cu_kv, scale_bmm1, _ = _make_case([1], [130], 16, 1)
    out = torch.empty(1, 16 * _HEAD_DIM, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(ValueError, match="head_dim_per_stage_kv must be > 0"):
        _run_staged(
            q,
            pool,
            block_tables,
            seq_lens,
            cu_q,
            cu_kv,
            out,
            scale_bmm1,
            torch.ones(1, dtype=torch.float32, device="cuda"),
            1,
            130,
            0,
        )


def test_fmha_paged_context_fp8_rejects_a_pool_without_kv_heads():
    """The Q / KV head ratio check runs after the KV-head count check (no integer division by zero)."""
    q, pool, block_tables, seq_lens, cu_q, cu_kv, scale_bmm1, _ = _make_case([1], [130], 16, 1)
    empty_pool = torch.empty(
        (pool.shape[0], 0, pool.shape[2], pool.shape[3]), dtype=pool.dtype, device="cuda"
    )
    out = torch.empty(1, 16 * _HEAD_DIM, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(ValueError, match="positive KV head count"):
        _run_staged(
            q,
            empty_pool,
            block_tables,
            seq_lens,
            cu_q,
            cu_kv,
            out,
            scale_bmm1,
            torch.ones(1, dtype=torch.float32, device="cuda"),
            1,
            130,
            _HEAD_DIM,
        )


def test_fmha_paged_context_fp8_fake_declines():
    """Only a real query can probe the native runner for a precompiled kernel."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        q = torch.empty((8, 4, 256), dtype=torch.float8_e4m3fn, device="cuda")
        kv_pool = torch.empty((4, 2, 1, 32, 256), dtype=torch.float8_e4m3fn, device="cuda")
        block_tables = torch.zeros((1, 4), dtype=torch.int32, device="cuda")
        seq_lens = torch.full((1,), 8, dtype=torch.int32, device="cuda")
        cu = torch.tensor([0, 8], dtype=torch.int32, device="cuda")
        out = torch.empty((8, 4, 256), dtype=torch.bfloat16, device="cuda")
        scale = torch.ones(1, dtype=torch.float32, device="cuda")
        took = _run_staged(q, kv_pool, block_tables, seq_lens, cu, cu, out, scale, scale, 8, 8, 256)
    assert took is False
