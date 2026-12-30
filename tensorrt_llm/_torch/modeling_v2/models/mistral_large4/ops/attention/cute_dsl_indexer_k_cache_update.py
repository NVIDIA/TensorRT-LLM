# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# FORKED_FROM: tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/ops/attention/cute_dsl_indexer_k_cache_update.py@9d50cf3c65  # noqa: E501
"""Norm, rope, fp8-pack and append the DSA indexer keys to the paged K cache, in one launch."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import torch

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels import (
    _indexer_k_cache_update_kernel as _kernel,
)

_HEAD_DIM = 128
_ROPE_DIM = 64
_HALF = _ROPE_DIM // 2
_SCALE_BYTES = 4
#: The kernel's LayerNorm epsilon, a compile-time constant (not a parameter).
NORM_EPS = 1.0e-6
_E4M3_MAX = 448.0
_MIN_AMAX = 1.0e-12

#: The two launch shapes the kernel's own wrapper picks between: 2 rows per CTA
#: up to `_SMALL_TOKEN_THRESHOLD` tokens, 8 above.
_ROWS_PER_BLOCK = (_kernel._SMALL_TOKEN_ROWS_PER_BLOCK, _kernel._FUSED_CAT_SCATTER_ROWS_PER_BLOCK)


@dataclass(frozen=True)
class CompiledIndexerKCacheUpdate:
    """One launcher per (rows per CTA, vectorised input loads), and the flags they share."""

    fns: Mapping[tuple[int, bool], Callable]
    is_neox: bool
    cache_contiguous: bool


def build(
    device_id: int, *, is_neox: bool, cache_contiguous: bool, use_pdl: bool | None = None
) -> CompiledIndexerKCacheUpdate:
    """Compile the four launchers a step can need: 2 or 8 rows per CTA, scalar or 8-byte loads.

    `cache_contiguous` must describe every cache view the launchers will write:
    the contiguous variant addresses a strided per-layer view as if it were
    dense. Four compiles of a few seconds each, cached per process by the kernel
    module; allocates nothing. ue8m0 scales are fixed; PDL follows `use_pdl` when
    supplied, or ``TRTLLM_ENABLE_PDL`` at load time.
    """
    fns = {}
    pdl = get_env_enable_pdl() if use_pdl is None else bool(use_pdl)
    for rows_per_block in _ROWS_PER_BLOCK:
        for vectorized in (False, True):
            fns[(rows_per_block, vectorized)] = (
                _kernel.compile_indexer_k_norm_rope_fp8_cache_update(
                    device_id=device_id,
                    use_ue8m0=True,
                    is_neox=bool(is_neox),
                    rows_per_block=rows_per_block,
                    vectorized_loads=vectorized,
                    cache_contiguous=bool(cache_contiguous),
                    use_pdl=pdl,
                )
            )
    return CompiledIndexerKCacheUpdate(
        fns=fns, is_neox=bool(is_neox), cache_contiguous=bool(cache_contiguous)
    )


#: What every Mistral Large 4 cell shares: interleaved rope over its YaRN + LeRoPE
#: table of max_seq_len 9216 rows, a 44-layer pool of 64 blocks (layer 3 written),
#: 8-byte-aligned keys, no padding rows.
_ML4 = dict(pool_layers=44, blocks=64, pad_rows=0, misalign=False, is_neox=False, table="yarn")
#: The Mistral Large 4 NVFP4 target's: the same, over its YaRN factor 2048 table of
#: max_seq_len 32768 rows. `layout` says which view the cache is: absent, the
#: strided per-layer view above (the V1 DSA cache manager's); "v2", the view
#: the engine's default `DSACacheManagerV2` hands out, rebuilt: contiguous
#: `[blocks * 44 - layer, 32, 1, 132]` from the layer's first page, a block's
#: page at `block * 44` (see `note`); "manager_v2", that view and the slot
#: mappings taken from a real manager whose quota is `blocks` pages, with one
#: request per `requests` entry (that many new tokens after `cached` cached
#: ones) and the view of model layer `model_layer`.
_ML4_32K = dict(_ML4, max_seq_len=32768, yarn_factor=2048.0)
_ML4_32K_V2 = dict(_ML4_32K, layout="v2")
_ML4_32K_MGR = dict(_ML4_32K, layout="manager_v2", blocks=1100)
#: The largest pool one rank of the NVFP4 target can hold, a deliberate
#: overestimate: 276.62 GiB per GB300 less 143.24 GiB of weights leaves room
#: for 94659 blocks of 32 tokens at the 47280 bytes a token takes in the 72
#: latent and 44 indexer rows; the V2 manager's slot range runs about 5% past
#: its quota, and 110592 blocks clear both.
_ML4_NVFP4_MAX_BLOCKS = 110592
#: The same bound for one rank of the NVFP4 eight-GPU targets, again an
#: overestimate: a tep8 or tp8 rank holds 73.61 GiB of weights and a dep8 rank
#: 89.29 GiB (computed from the shard headers), so 203.01 and 187.33 GiB of a
#: GB300 are left, device memory for 144075 and 132949 V2 slots at 1512960 bytes
#: a slot (32 tokens of 47280 bytes). The manager backs every slot of its range,
#: past its quota or not, with device memory, so 147456 blocks clear any pool a
#: tep8, tp8 or dep8 rank can allocate.
_ML4_NVFP4_8GPU_MAX_BLOCKS = 147456
#: Max_batch_size 16 requests packed to 32768 new tokens, lengths on either side
#: of the page (32), the 2-row launcher's last count (1024) and index_topk (2048).
_ML4_32K_PACKED = (1, 31, 32, 33, 63, 64, 65, 1023, 1024, 1025, 2047, 2049, 4095, 4097, 8191, 8928)
#: The tp4 deployment at the checkpoint's own context: max_seq_len 1048576 with chunked
#: prefill on and max_num_tokens 32768 (the chunk), over its YaRN factor 2048 table of
#: 1048576 rows with its values rounded to bf16 (`table_dtype`), as the target's rope
#: tables hold them. `requests` and `cached` place a step's rows on every layout:
#: request i's `requests[i]` rows at positions `cached[i]..cached[i] + requests[i] - 1`.
#: The manager cells build it at max_num_tokens 32768 apart from max_seq_len.
#: Named `_TP4` (tp4's `_ML4_1M*`; only tp4's cells use them): tep4's and dep4's `_ML4_1M`,
#: `_ML4_1M_V2` and `_ML4_1M_MGR` hold no `table_dtype` (an fp32 table) and no
#: `max_num_tokens` key, and tep4's `_ML4_1M_PACKED*` and `_ML4_1M_MIXED_CACHED` are other
#: steps (`_ML4_1M_MIXED_TP4` equals tep4's `_ML4_1M_MIXED`, and keeps its partner's suffix).
_ML4_1M_TP4 = dict(_ML4, max_seq_len=1048576, yarn_factor=2048.0, table_dtype="bfloat16")
_ML4_1M_V2_TP4 = dict(_ML4_1M_TP4, layout="v2")
_ML4_1M_MGR_TP4 = dict(_ML4_1M_TP4, layout="manager_v2", max_num_tokens=32768)
#: One chunk packing four requests: the last 16384 rows of a 1048576-token request,
#: 8192 rows past a 524288-token prefix, a first chunk and a short one past 2048.
_ML4_1M_PACKED_TP4 = (16384, 8192, 4096, 4096)
_ML4_1M_PACKED_CACHED_TP4 = (1032192, 524288, 0, 2048)
#: A mixed chunk step of max_batch_size 16: three context chunks (one ending at position
#: 1048575) ahead of 13 decode rows across the 1M range.
_ML4_1M_MIXED_TP4 = (20000, 9000, 3755, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1)
_ML4_1M_MIXED_CACHED_TP4 = (
    1028576,
    524288,
    0,
    1048575,
    1048544,
    1015808,
    1015807,
    524288,
    262144,
    131072,
    65536,
    32768,
    32767,
    16384,
    2048,
    1,
)
#: The NVFP4 target at the checkpoint's own context: max_seq_len 1048576 with
#: chunked prefill (max_num_tokens 32768), over the 1048576-row YaRN factor 2048
#: table (or the 1048576-row identity table). On a "v2" view as on the manager,
#: `requests` and `cached` put each request's new rows at positions
#: cached..cached+new-1. tep4's cells use these `_ML4_1M*`, and dep4's `_ML4_1M`,
#: `_ML4_1M_V2` and `_ML4_1M_MGR` (tp4's are the `_TP4` ones above: a bf16-rounded
#: table, the manager's max_num_tokens named in the spec).
_ML4_1M = dict(_ML4, max_seq_len=1048576, yarn_factor=2048.0)
_ML4_1M_V2 = dict(_ML4_1M, layout="v2")
_ML4_1M_MGR = dict(_ML4_1M, layout="manager_v2")
#: Max_batch_size 16 chunk tails packed to 32768 rows (the new tokens, then each
#: one's cached prefix): a decode-sized tail at position 1048575, lengths across
#: the page, launcher and index_topk edges, prefixes across 32768 and 2^16..2^19.
_ML4_1M_PACKED = (1, 7, 31, 32, 33, 100, 255, 257, 513, 1023, 1025, 2047, 2049, 8191, 8193, 9011)
_ML4_1M_PACKED_CACHED = (
    1048575, 0, 1, 31, 32, 33, 2047, 2048, 2049, 32767, 65535, 131072, 262143, 500000, 0, 0,
)  # fmt: skip
#: A mixed step at 1M: three chunks (32755 rows) ahead of 13 decode rows whose
#: prefixes reach 1048575.
_ML4_1M_MIXED = (20000, 9000, 3755) + (1,) * 13
_ML4_1M_MIXED_CACHED = (
    1028576, 500000, 0, 1048575, 1048544, 524287, 131071, 32768, 32767, 2048, 2047, 64, 33, 32,
    2, 1,
)  # fmt: skip
#: The dep4 deployment's mixed step at 1M: three chunks (32755 rows; one fresh, two
#: behind prefixes of 100000 and 65536) ahead of 13 decode rows whose prefixes
#: run from 1048575 down across 2^19..2^15, index_topk and the page to 1.
_ML4_1M_DEP4_MIXED = (20000, 9000, 3755) + (1,) * 13
_ML4_1M_DEP4_MIXED_CACHED = (
    100000, 0, 65536, 1048575, 524288, 262144, 131072, 65536, 32768, 32767, 2048, 2047, 33, 32,
    2, 1,
)  # fmt: skip
#: The dep4 deployment's long-family decode graphs at 1M (`boot_capture` cells). The
#: engine captures each batch b of 1/2/4/8/16 on its CUDA-graph warm-up batch:
#: one dummy of max_seq_len - 1 = 1048575 keys (its new key at position
#: 1048574) ahead of b - 1 one-key fillers, each a request of its own (position
#: 0 in a page of its own). Attention DP then pads every rank to the largest
#: rank's batch with one padding dummy repeated (`pad_rows` rows of one request:
#: position 0, one slot pair, one key), so a rank replays the graph with its own
#: live rows ahead of them, an idle rank with its one-key attention-DP dummy.
#: The slot mappings are the metadata's max_num_tokens buffers.
_ML4_1M_DEP4_BOOT = dict(
    _ML4_1M_V2, blocks=1100, graph=True, top_position=True, slot_rows=32768, boot_capture=True
)


class CuteDslIndexerKCacheUpdate(OpWrapper):
    """Turn this step's pre-norm indexer keys into indexer K cache entries, in place.

    For each of the first `num_tokens` rows of `indexer_k` (`[T, 128]` bf16, its
    rows at any stride, each row contiguous):

    1. LayerNorm over the row (`eps = 1e-6`, fp32 `norm_weight` / `norm_bias`),
       rounded to bf16;
    2. rope on the first 64 dims at `position_ids[t]`, from
       `rotary_cos_sin[pos] = [[cos(32)], [sin(32)]]`, rounded to bf16: NeoX
       halves (`is_neox=True`: dims `i` and `i + 32` rotate by column `i`) or
       interleaved pairs (`is_neox=False`: dims `2i` and `2i + 1` rotate by
       column `i`). The last 64 dims are not rotated;
    3. `scale = max(amax, 1e-12) / 448` rounded up to a power of two, and the
       e4m3 codes `row / scale`;
    4. the 128 code bytes go to flat byte `slot_mapping_fp8[t]` of `k_cache`
       and the fp32 scale to flat byte `slot_mapping_scale[t]`, where "flat"
       is the logical row-major index of `k_cache`'s `[blocks, page, 1, D]`
       shape, mapped through its strides. A row with either slot negative is
       skipped.

    `k_cache` is written in place and returned. Nothing else is written.

    The call is `indexer_k_norm_rope_fp8_cache_update`, a CuTe DSL kernel's
    Python launcher (no `torch.ops` registration), launched once. It lives in
    the family's private kernel module `_indexer_k_cache_update_kernel`.
    """

    ARCHS = frozenset({Arch.SM_103})

    # The Mistral Large 4 FP8 target writes its 44 full indexer layers: decode
    # batches 1..16 (captured at 1, 2, 4, 8, 16), prefill up to its max_num_tokens
    # 9216 at positions 0..9215, interleaved rope, and its 18 NoPE indexer layers
    # with an identity table. The NVFP4 target (`_ML4_32K` cells) is the same forward at
    # max_seq_len = max_num_tokens = 32768 with chunked prefill off: a context
    # step of up to 32768 rows (one request, or up to 16), decode rows at
    # positions up to 32767, graphs 1/2/4/8/16 padded. Its tep8, tp8 and dep8
    # deployments make the same call on every rank (the indexer is whole on every
    # rank: replicated at tep8 and tp8, data parallel at dep8), on a larger
    # pool: a tep8 or tp8 rank holds 73.61 GiB of weights, a dep8 rank 89.29
    # GiB, a tep4 rank 143.24 GiB. In the cells without a
    # `layout` the K pool is one block-major allocation of every indexer layer,
    # so a layer's cache is a strided view whose blocks are dense; the engine's
    # default manager hands out a contiguous view instead (`note`), and the
    # target picks the launchers by `k_cache.is_contiguous()`, so its calls
    # run the contiguous launchers. 32 tokens per page, 132 bytes per token.
    # The NVFP4 tp4 deployment at max_seq_len 1048576 (`_ML4_1M_TP4` cells) is that forward
    # with chunked prefill on: a step still holds at most 32768 rows
    # (max_num_tokens, the chunk), but a context chunk's rows sit at positions
    # cached..cached+new-1 after a cached prefix of up to 1048576 - new (one
    # request, or up to 16 packed, decode rows behind them), decode rows sit
    # anywhere up to 1048575, and the tables have 1048576 rows. Its keys and
    # its table rows are the same per row at every length, so the `_ML4_32K`
    # cells carry over what does not depend on the position.
    # The tep4 and tep8 NVFP4 targets at the checkpoint's own context (`_ML4_1M`
    # cells; the indexer is replicated at both, so the call is the same) run
    # max_seq_len 1048576 with chunked prefill on and max_num_tokens 32768:
    # a context step is still at most 32768 rows, but every chunk after a
    # request's first sits behind its cached prefix (rows at positions
    # cached..cached+new-1, up to 1048575), decode rows reach position 1048575,
    # and both tables have 1048576 rows. Its manager cells hold a whole 1M
    # request, so their pools pass the pre-merge budget and are `large`; the
    # `v2` cells at the same positions are their pre-merge share.
    # The dep4 NVFP4 target at the checkpoint's own context (`_ML4_1M` cells)
    # runs max_seq_len 1048576 with chunked prefill on and max_num_tokens 32768
    # per rank, attention data parallel (each rank appends its own requests'
    # keys to its own pool): a context step is still at most 32768 rows, but
    # every chunk after a request's first sits behind its cached prefix (rows
    # at positions cached..cached+new-1, up to 1048575), decode rows reach
    # position 1048575, and both tables have 1048576 rows. Its decode graphs
    # are captured at boot on the warm-up batch and replayed behind attention
    # DP's padding dummy (`boot_capture`, `_ML4_1M_DEP4_BOOT`). Its manager cells
    # hold a whole 1M request, so their pools pass the pre-merge budget and are
    # `large` (device peaks 58.42 GiB at a 33792-page quota, 124.95 GiB at
    # 73728); the `v2` cells at the same positions are their pre-merge share.
    # A cell's spec is one of the bases above with its own keys over it.
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="interleaved rope, decode batch 1 (captured): one row in a 2-row CTA",
            spec=dict(_ML4, tokens=1, graph=True),
        ),
        Cell(
            why="interleaved rope, decode batch 16 (captured), its last 3 rows padding at slot -1",
            spec=dict(_ML4, tokens=16, graph=True, pad_rows=3),
        ),
        Cell(
            why="a NoPE indexer layer at decode batch 16 (captured): identity table, no rotation",
            spec=dict(_ML4, tokens=16, graph=True, table="identity"),
        ),
        Cell(
            why="interleaved prefill at 1024 rows: the last count of the 2-row-per-CTA launcher",
            spec=dict(_ML4, tokens=1024),
        ),
        Cell(
            why="interleaved prefill at 1025 rows: the first count of the 8-row-per-CTA launcher",
            spec=dict(_ML4, tokens=1025),
        ),
        Cell(
            why="interleaved keys not 8-byte aligned: the scalar-load launcher",
            spec=dict(_ML4, tokens=33, misalign=True),
        ),
        Cell(
            why="32768-row prefill on the strided view, positions 0..32767, YaRN factor 2048: "
            "the strided 8-row launcher at the NVFP4 target's max_num_tokens",
            spec=dict(_ML4_32K, tokens=32768, blocks=1100),
        ),
        Cell(
            why="32768 rows, engine V2 manager, layer 68 (pool row 42): one request at positions "
            "0..32767, the contiguous 8-row launcher",
            spec=dict(_ML4_32K_MGR, tokens=32768, requests=(32768,), model_layer=68),
        ),
        Cell(
            why="32768 rows, engine V2 manager, NoPE layer 71 (the last pool row, 43): identity "
            "table over positions 0..32767",
            spec=dict(
                _ML4_32K_MGR, tokens=32768, requests=(32768,), model_layer=71, table="identity"
            ),
        ),
        Cell(
            why="32768-table decode batch 1 (captured), V2 view, last row: position 32767, "
            "the contiguous 2-row launcher",
            spec=dict(_ML4_32K_V2, tokens=1, graph=True, top_position=True, layer=43),
        ),
        Cell(
            why="1M-table decode batch 1 (captured), V2 view: position 1048575, the table's "
            "last row",
            spec=dict(_ML4_1M_V2_TP4, tokens=1, graph=True, top_position=True, layer=43),
        ),
        Cell(
            why="strided indexer_k rows (row_stride=192, leading 128 cols of wk|weights_proj): "
            "8-byte aligned vectorized path, captured on V2 view",
            spec=dict(_ML4_1M_V2, blocks=1100, tokens=64, graph=True, row_stride=192, layer=20),
        ),
        Cell(
            why="strided indexer_k rows (row_stride=130): 4-byte aligned rows taking scalar-load path",
            spec=dict(_ML4_1M_V2, blocks=1100, tokens=33, row_stride=130),
        ),
    )

    note = """
    Fused CuTe DSL indexer K-side LayerNorm + RoPE + FP8 quantization + paged cache scatter.
    Supports runtime `indexer_k` row stride (e.g. reading `kw[:, :128]` in place from a 192-wide
    projection output). Covers 2-row vs 8-row CTA launchers (1024/1025), aligned vector vs scalar
    load paths, padding slots (-1), NoPE identity table, 32K V2 manager, and 1M mixed steps.
    """

    def __call__(
        self,
        indexer_k: torch.Tensor,
        norm_weight: torch.Tensor,
        norm_bias: torch.Tensor,
        position_ids: torch.Tensor,
        rotary_cos_sin: torch.Tensor,
        k_cache: torch.Tensor,
        slot_mapping_fp8: torch.Tensor,
        slot_mapping_scale: torch.Tensor,
        num_tokens: int,
        *,
        is_neox: bool,
        compiled: CompiledIndexerKCacheUpdate,
        validate: bool = False,
    ) -> torch.Tensor:
        rows_per_block = _kernel._select_rows_per_block(int(num_tokens))
        vectorized = _kernel._can_vectorize_loads(indexer_k)
        _kernel.indexer_k_norm_rope_fp8_cache_update(
            indexer_k,
            norm_weight,
            norm_bias,
            position_ids,
            rotary_cos_sin,
            k_cache,
            slot_mapping_fp8,
            slot_mapping_scale,
            num_tokens,
            use_ue8m0=True,
            is_neox=is_neox,
            compiled_fn=compiled.fns[(rows_per_block, vectorized)],
            validate=validate,
        )
        return k_cache

    def reference(
        self,
        indexer_k: torch.Tensor,
        norm_weight: torch.Tensor,
        norm_bias: torch.Tensor,
        position_ids: torch.Tensor,
        rotary_cos_sin: torch.Tensor,
        k_cache: torch.Tensor,
        slot_mapping_fp8: torch.Tensor,
        slot_mapping_scale: torch.Tensor,
        num_tokens: int,
        *,
        is_neox: bool,
        compiled: CompiledIndexerKCacheUpdate,
        validate: bool = False,
    ) -> torch.Tensor:
        """The cache image after the write, as a fresh contiguous tensor shaped like `k_cache`.

        `k_cache` is read (the bytes not written keep their value), not modified.
        LayerNorm and rope run in fp64 and are rounded to bf16 at the two points
        the kernel materialises bf16; the scale and codes are then exact.
        `compiled` and `validate` are not read.
        """
        n = int(num_tokens)
        dev = indexer_k.device
        x = indexer_k[:n].double()
        mean = x.mean(dim=-1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=-1, keepdim=True)
        normed = (x - mean) * torch.rsqrt(
            var + NORM_EPS
        ) * norm_weight.double() + norm_bias.double()
        normed = normed.float().to(torch.bfloat16).double()

        pe, nope = normed[:, :_ROPE_DIM], normed[:, _ROPE_DIM:]
        table = rotary_cos_sin[
            position_ids[:n].long().clamp(0, rotary_cos_sin.shape[0] - 1)
        ].double()  # [n, 2, 32]
        cos, sin = table[:, 0], table[:, 1]
        if is_neox:
            partner = torch.cat([pe[:, _HALF:], pe[:, :_HALF]], dim=-1)
            cos_e, sin_e = torch.cat([cos, cos], -1), torch.cat([sin, sin], -1)
            sign = torch.cat([-torch.ones(_HALF), torch.ones(_HALF)])
        else:
            partner = pe.reshape(n, _HALF, 2).flip(-1).reshape(n, _ROPE_DIM)
            cos_e, sin_e = cos.repeat_interleave(2, -1), sin.repeat_interleave(2, -1)
            sign = torch.tensor([-1.0, 1.0]).repeat(_HALF)
        sign = sign.to(device=dev, dtype=torch.float64)
        pe = (pe * cos_e + sign * partner * sin_e).float().to(torch.bfloat16)
        row = torch.cat([pe.float(), nope.float()], dim=-1)  # [n, 128] fp32, bf16 values

        amax = row.abs().amax(dim=-1)
        floor = torch.tensor(_MIN_AMAX, dtype=torch.float32, device=dev)
        inv_max = torch.tensor(1.0 / _E4M3_MAX, dtype=torch.float32, device=dev)
        bits = (torch.maximum(amax, floor) * inv_max).contiguous().view(torch.int32)
        exp_bits = bits & 0x7F800000
        exp_bits = torch.where((bits & 0x007FFFFF) != 0, exp_bits + 0x00800000, exp_bits)
        scale = exp_bits.view(torch.float32)
        inv_scale = (0x7F000000 - exp_bits).view(torch.float32)
        codes = (row * inv_scale[:, None]).to(torch.float8_e4m3fn).view(torch.uint8)
        scale_bytes = scale.contiguous().view(torch.uint8).reshape(n, _SCALE_BYTES)

        out = k_cache.clone(memory_format=torch.contiguous_format)
        flat = out.view(-1)
        fp8_slot = slot_mapping_fp8[:n].long()
        scale_slot = slot_mapping_scale[:n].long()
        live = (fp8_slot >= 0) & (scale_slot >= 0)
        cols = torch.arange(_HEAD_DIM, device=dev)
        flat[(fp8_slot[live].unsqueeze(1) + cols).reshape(-1)] = codes[live].reshape(-1)
        cols = torch.arange(_SCALE_BYTES, device=dev)
        flat[(scale_slot[live].unsqueeze(1) + cols).reshape(-1)] = scale_bytes[live].reshape(-1)
        return out

    def is_valid(
        self,
        indexer_k: torch.Tensor,
        norm_weight: torch.Tensor,
        norm_bias: torch.Tensor,
        position_ids: torch.Tensor,
        rotary_cos_sin: torch.Tensor,
        k_cache: torch.Tensor,
        slot_mapping_fp8: torch.Tensor,
        slot_mapping_scale: torch.Tensor,
        num_tokens: int,
        *,
        is_neox: bool,
        compiled: CompiledIndexerKCacheUpdate,
        validate: bool = False,
    ) -> None:
        # Both are compile-time constants the wrapper does not check against the
        # call: the other rope mode writes plausible wrong keys, and contiguous
        # addressing on a strided per-layer view writes into other layers.
        assert compiled.is_neox == bool(is_neox), (
            f"compiled for is_neox={compiled.is_neox}, called with is_neox={is_neox}"
        )
        assert (
            indexer_k.ndim == 2
            and indexer_k.shape[1] == _HEAD_DIM
            and indexer_k.stride(1) == 1
            and indexer_k.stride(0) >= _HEAD_DIM
        ), (
            f"indexer_k must be 2-D [T, {_HEAD_DIM}] with contiguous, non-overlapping rows; "
            f"got shape {tuple(indexer_k.shape)} and strides {tuple(indexer_k.stride())}"
        )
        assert not compiled.cache_contiguous or k_cache.is_contiguous(), (
            "compiled with contiguous cache addressing but k_cache is a strided view "
            f"(stride {tuple(k_cache.stride())}); the kernel writes outside it"
        )
        # Everything below is what `validate=True` checks on the device; with it
        # off (every call inside a CUDA graph) nothing does.
        n = int(num_tokens)
        assert 0 <= n <= indexer_k.shape[0], (
            f"num_tokens {n} exceeds the {indexer_k.shape[0]} rows of indexer_k"
        )
        if n == 0:
            return
        pos = position_ids[:n]
        assert int(pos.min()) >= 0 and (
            rotary_cos_sin.shape[0] == 1 or int(pos.max()) < rotary_cos_sin.shape[0]
        ), (
            f"a position is outside the {rotary_cos_sin.shape[0]}-row rope table; "
            "the kernel reads past it"
        )
        fp8_slot, scale_slot = slot_mapping_fp8[:n], slot_mapping_scale[:n]
        assert bool(((fp8_slot >= 0) == (scale_slot >= 0)).all()), (
            "slot_mapping_fp8 and slot_mapping_scale disagree on which rows are written"
        )
        size = k_cache.numel()
        live = fp8_slot >= 0
        if bool(live.any()):
            f, s = fp8_slot[live], scale_slot[live]
            assert bool(((f % 4 == 0) & (s % 4 == 0)).all()), (
                "slots must be 4-byte aligned: the kernel stores 32-bit words"
            )
            assert int(f.max()) + _HEAD_DIM <= size and int(s.max()) + _SCALE_BYTES <= size, (
                f"a slot writes past the {size}-byte cache view"
            )


cute_dsl_indexer_k_cache_update = CuteDslIndexerKCacheUpdate()
