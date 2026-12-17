# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``K3GatedMLA`` on a real KV cache manager V2 and the engine's TRT-LLM attention metadata (one MLA layer, 96 heads,
BF16 latent cache, 64-token pages, random weights).

* Decode, fresh prefill and a mixed step against a plain fp32 MLA (``_reference``): the absorbed attention over the
  cached latent rows and this step's row, the output gate and o_proj. The step's cache rows must hold
  ``[RMSNorm(kv_a) | k_pe]``.
* The decode chain (FGS on, 1..64 rows) against the stock path (FGS off) on the same input and cache: the output and
  the whole pool bit for bit.
"""

import math

import pytest
import torch
from _mla_dep16_inputs import DV, LAT, NOPE, QLORA, ROPE, ROW, SCALE, H, driven_here, no_sentinel

import tensorrt_llm.bindings
from tensorrt_llm._torch.attention.backends.interface import KVCacheParams
from tensorrt_llm._torch.attention.backends.utils import get_attention_backend
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kimi_k3_mxfp4__sm_107__dep16 import fgs, mla
from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kimi_k3_mxfp4__sm_107__dep16.ops.mla.mla_decode_fgs import (  # noqa: E501
    mla_decode_fgs,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.utils import AuxStreamType
from tensorrt_llm.llmapi.llm_args import KvCacheConfig
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.skipif(not driven_here(mla_decode_fgs), reason="mla_decode_fgs.ARCHS")

HIDDEN = 7168
PAGE = 64
EPS = 1e-5
MAX_REQUESTS = 72
MAX_SEQ = 1024


class _Env:
    """One MLA layer's BF16 latent cache in a KV cache manager V2, rows written through the manager's block ids."""

    def __init__(self) -> None:
        self.manager = KVCacheManagerV2(
            KvCacheConfig(
                max_tokens=MAX_REQUESTS * MAX_SEQ, enable_block_reuse=False, host_cache_size=0
            ),
            tensorrt_llm.bindings.internal.batch_manager.CacheType.SELFKONLY,
            num_layers=1,
            num_kv_heads=1,
            head_dim=ROW,
            tokens_per_block=PAGE,
            max_seq_len=MAX_SEQ,
            max_batch_size=MAX_REQUESTS,
            mapping=Mapping(),
            dtype=tensorrt_llm.bindings.DataType.BF16,
        )
        assert self.manager.add_dummy_requests(list(range(MAX_REQUESTS)), [MAX_SEQ] * MAX_REQUESTS)

    def pool(self) -> torch.Tensor:
        return self.manager.get_buffers(0)

    def blocks(self, request: int):
        return list(self.manager.get_batch_cache_indices([request])[0])

    def rows(self, request: int, count: int) -> torch.Tensor:
        blocks, pool = self.blocks(request), self.pool()
        return torch.cat(
            [pool[blocks[p // PAGE], 0, : min(PAGE, count - p), 0] for p in range(0, count, PAGE)]
        )

    def fill(self, request: int, count: int, gen: torch.Generator) -> None:
        rows = no_sentinel(
            (torch.randn(count, ROW, generator=gen, device="cuda") * 0.5).to(torch.bfloat16)
        )
        blocks, pool = self.blocks(request), self.pool()
        for p in range(0, count, PAGE):
            pool[blocks[p // PAGE], 0, : min(PAGE, count - p), 0] = rows[p : p + PAGE]

    def metadata(self, ctx_lens, gen_cached):
        """Metadata of a step with fresh context requests ``ctx_lens`` and one-token generation requests whose cached
        lengths are ``gen_cached`` (requests numbered contexts first)."""
        seq_lens = list(ctx_lens) + [1] * len(gen_cached)
        md = get_attention_backend("TRTLLM").Metadata(
            seq_lens=torch.tensor(seq_lens, dtype=torch.int),
            request_ids=list(range(len(seq_lens))),
            max_num_requests=MAX_REQUESTS,
            num_contexts=len(ctx_lens),
            prompt_lens=list(ctx_lens) + [n + 1 for n in gen_cached],
            max_num_tokens=8192,
            kv_cache_manager=self.manager,
            kv_cache_params=KVCacheParams(
                use_cache=True, num_cached_tokens_per_seq=[0] * len(ctx_lens) + list(gen_cached)
            ),
            mapping=Mapping(),
        )
        md.prepare()
        return md

    def shutdown(self) -> None:
        self.manager.shutdown()


def _layer(seed: int) -> mla.K3GatedMLA:
    layer = mla.K3GatedMLA(
        hidden_size=HIDDEN, num_heads=H, q_lora_rank=QLORA, kv_lora_rank=LAT, qk_nope_head_dim=NOPE,
        qk_rope_head_dim=ROPE, v_head_dim=DV, rms_norm_eps=EPS, dtype=torch.bfloat16, layer_idx=0,
        use_output_gate=True, max_position_embeddings=MAX_SEQ, model_config=ModelConfig(mapping=Mapping()),
        aux_stream_dict={AuxStreamType.Attention: torch.cuda.Stream()},
    ).cuda()  # fmt: skip
    gen = torch.Generator(device="cuda").manual_seed(seed)
    with torch.no_grad():
        for name, param in layer.named_parameters():
            if name in ("k_b_proj_trans", "v_b_proj"):
                continue
            if name.endswith("layernorm.weight"):
                param.copy_(1.0 + 0.1 * torch.randn(param.shape, generator=gen, device="cuda"))
            else:
                param.copy_(
                    torch.randn(param.shape, generator=gen, device="cuda")
                    / math.sqrt(param.shape[-1])
                )
        w = layer.kv_b_proj.weight
        layer.k_b_proj_trans.copy_(w[: H * NOPE].view(H, NOPE, LAT).transpose(1, 2))
        layer.v_b_proj = torch.nn.Parameter(w[H * NOPE :].view(H, DV, LAT), requires_grad=False)
    return layer


def _rms(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w.float()


def _reference(layer, x, history, causal_groups):
    """fp32 MLA of the rows ``x``: for row ``t``, the keys are ``history[t]`` (cached latent rows ``[n, 576]``) then
    the step's rows of the same request up to ``t`` (``causal_groups`` lists each request's step rows). Returns the
    output and each row's latent ``[RMSNorm(kv_a) | k_pe]``."""
    f = {n: p.float() for n, p in layer.named_parameters()}
    xf = x.float()
    qkv_a = xf @ f["kv_a_proj_with_mqa.weight"].t()
    q_a, kv_a, k_pe = qkv_a.split([QLORA, LAT, ROPE], -1)
    q = (_rms(q_a, f["q_a_layernorm.weight"]) @ f["q_b_proj.weight"].t()).view(-1, H, NOPE + ROPE)
    kv_c = _rms(kv_a, f["kv_a_layernorm.weight"])
    latent_rows = torch.cat([kv_c, k_pe], -1)
    q_lat = torch.einsum("tsd,skd->tsk", q[..., :NOPE], f["k_b_proj_trans"])
    fused_q = torch.cat([q_lat, q[..., NOPE:]], -1)
    attn = torch.empty(x.shape[0], H, LAT, device=x.device)
    for group in causal_groups:
        for i, t in enumerate(group):
            keys = torch.cat([history[t].float(), latent_rows[group[: i + 1]]])
            p = torch.softmax((fused_q[t] @ keys.t()) * SCALE, -1)
            attn[t] = p @ keys[:, :LAT]
    out = torch.einsum("thk,hvk->thv", attn, f["v_b_proj"]).reshape(x.shape[0], H * DV)
    gated = out * torch.sigmoid(xf @ f["g_proj.weight"].t())
    return gated @ f["o_proj.weight"].t(), latent_rows


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).norm() / b.float().norm())


# Eight GEMM / norm outputs and the attention output are rounded to bf16 on the way (2^-8 relative each); a relative
# L2 error of 2e-2 holds their sum with margin and still fails on a wrong head, row or page.
_BAND = 2e-2


@pytest.mark.parametrize(
    "ctx_lens,gen_cached",
    [((), (300,)), ((), (300, 64, 1, 900)), ((), tuple(130 + 7 * i for i in range(65))), ((100, 7), ()),
     ((33,), (200, 63, 5))],
    ids=["decode_b1", "decode_b4", "decode_b65", "prefill_fresh", "mixed"],
)  # fmt: skip
@torch.no_grad()
def test_layer_against_reference(ctx_lens, gen_cached) -> None:
    env = _Env()
    try:
        gen = torch.Generator(device="cuda").manual_seed(len(ctx_lens) * 100 + len(gen_cached))
        layer = _layer(7)
        contexts = len(ctx_lens)
        for i, n in enumerate(gen_cached):
            env.fill(contexts + i, n, gen)
        md = env.metadata(ctx_lens, gen_cached)
        tokens = sum(ctx_lens) + len(gen_cached)
        x = no_sentinel(
            torch.randn(tokens, HIDDEN, generator=gen, device="cuda").to(torch.bfloat16)
        )
        history, groups, start = [], [], 0
        for n in ctx_lens:
            history += [torch.empty(0, ROW, device="cuda")] * n
            groups.append(list(range(start, start + n)))
            start += n
        for i, n in enumerate(gen_cached):
            history.append(env.rows(contexts + i, n))
            groups.append([start])
            start += 1
        want, latent_rows = _reference(layer, x, history, groups)
        got = layer(None, x, md)
        torch.cuda.synchronize()
        assert got.shape == (tokens, HIDDEN) and bool(torch.isfinite(got).all())
        assert _rel(got, want) <= _BAND, f"relative L2 error {_rel(got, want):.2e}"
        written = torch.cat(
            [
                env.rows(r, n)[-len(g) :]
                for r, (n, g) in enumerate(
                    zip(list(ctx_lens) + [c + 1 for c in gen_cached], groups)
                )
            ]  # fmt: skip
        )
        assert _rel(written, latent_rows[sum(groups, [])]) <= _BAND
    finally:
        env.shutdown()


@pytest.fixture
def fgs_on(monkeypatch):
    for name in ("_edge_windows", "_owned", "MIN_ROWS", "MAX_ROWS", "MLA_MIN_ROWS", "MLA_MAX_ROWS"):
        monkeypatch.setattr(fgs, name, getattr(fgs, name))
    for name in ("_declared", "_rows", "_declared_windows", "_device_workspaces"):
        monkeypatch.setattr(fgs, name, {})
    fgs.install(True)
    yield


@pytest.mark.parametrize("rows", [1, 16, 64], ids=lambda r: f"rows{r}")
@torch.no_grad()
def test_chain_matches_stock_path(fgs_on, rows) -> None:
    env = _Env()
    try:
        gen = torch.Generator(device="cuda").manual_seed(rows)
        layer = _layer(11)
        # The cached rows plus the step's row must fit in MAX_SEQ.
        cached = [200 + (37 * i) % (MAX_SEQ - 224) for i in range(rows)]
        for i, n in enumerate(cached):
            env.fill(i, n, gen)
        md = env.metadata((), cached)
        x = no_sentinel(torch.randn(rows, HIDDEN, generator=gen, device="cuda").to(torch.bfloat16))
        start = env.pool().clone()

        stock = layer(None, x, md).clone()
        stock_pool = env.pool().clone()
        env.pool().copy_(start)

        with fgs.model_scope():
            lease = layer.k3_chain_begin(rows, md)
            assert lease is not None, "the chain must run at these rows"
            lease.tensor.copy_(x)
            out = layer(None, lease.tensor, md)
            chained = out.clone()
            attn_o = fgs.lease_containing(out)
            assert (attn_o is not None) == fgs.on(fgs.MLA_ATTN_O, rows)
            if attn_o is not None:
                fgs.consumed(attn_o)
        torch.cuda.synchronize()
        assert torch.equal(chained, stock)
        assert torch.equal(env.pool().view(torch.int16), stock_pool.view(torch.int16))
    finally:
        env.shutdown()
