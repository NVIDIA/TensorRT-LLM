# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os

import torch

from tensorrt_llm._torch.cute_dsl_utils import load_flash_attn_cute_forward
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ._key_padding import KeyPadding


def _install_flash_attn_tile_scheduler_compatibility() -> None:
    """Preserve FA4's four-axis tile coordinates when CUTLASS replaces the base scheduler's three-axis accessor."""
    try:
        from flash_attn.cute import tile_scheduler
    except (ImportError, OSError):
        return
    import cutlass.cute as cute
    from cutlass.cutlass_dsl import Boolean, extract_mlir_values

    work_tile_info = tile_scheduler.WorkTileInfo
    if "__init__" in vars(work_tile_info):
        return

    def __init__(self, tile_idx: cute.Coord, is_valid_tile: Boolean) -> None:
        self._tile_idx = tile_idx
        self._is_valid_tile = Boolean(is_valid_tile)
        self._tile_idx_num_values = None

    def __extract_mlir_values__(self) -> list:
        tile_idx_values = extract_mlir_values(self._tile_idx)
        valid_values = extract_mlir_values(self._is_valid_tile)
        self._tile_idx_num_values = len(tile_idx_values)
        return tile_idx_values + valid_values

    @cute.jit
    def tile_idx(self) -> cute.Coord:
        return self._tile_idx

    @cute.jit
    def is_valid_tile(self) -> Boolean:
        return self._is_valid_tile

    work_tile_info.__init__ = __init__
    work_tile_info.__extract_mlir_values__ = __extract_mlir_values__
    work_tile_info.tile_idx = property(tile_idx)
    work_tile_info.is_valid_tile = property(is_valid_tile)


# FA4 reads this setting when its CuTe interface is first imported.
os.environ.setdefault("FA_DISABLE_2CTA", "1")
# Read once here as well: any other value leaves FA4's 2-CTA forward enabled.
_FA4_ONE_CTA = os.environ["FA_DISABLE_2CTA"] == "1"
_flash_attn_fwd_import_error = None
try:
    _flash_attn_fwd = load_flash_attn_cute_forward()
    _install_flash_attn_tile_scheduler_compatibility()
except (AttributeError, ImportError, OSError) as e:
    _flash_attn_fwd = None
    _flash_attn_fwd_import_error = e


# Query rows one FA4 CTA owns on SM100-class GPUs for a non-causal call longer than one tile: two
# 128-row tiles.
_FA4_SM100_QUERY_ROWS_PER_CTA = 256
# FA4 splits keys into ranges of whole 128-key tiles; the tail split is kept to more than four.
_FA4_MIN_KEY_ROWS_TO_SPLIT = 4 * 128 + 1
# Key ranges the tail call requests per head. The count is fixed, so a split tail's result depends
# on neither the head count nor the SM count; (head, range) blocks beyond the SM count queue.
_FA4_TAIL_KEY_SPLITS = 16


def _tail_split_rows(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool) -> int:
    """Return the query rows of the first of two FA4 calls, or 0 to keep a single call.

    FA4 gives every (head, 256 query rows) block to one persistent CTA, so a call takes
    ``ceil(heads * ceil(Sq / 256) / SMs)`` rounds. When the blocks of the partial last 256 rows
    push the call into one more round, that round runs on at most ``heads`` of the SMs and costs
    as much as a full one. Those few rows are cheaper as a second call whose keys are split into
    ranges, which puts the idle SMs to work. This rule decides when two calls save a round; the
    caller requests the tail's key ranges. The split is kept to the measured cases: the heads
    fill at most half of the SMs and the keys span more than four 128-key tiles. Every row still
    attends to the same keys; the split rows accumulate over key ranges in FP32 before the single
    rounding to the output dtype.

    The 256-rows-per-CTA model is that of FA4's one-CTA forward on SM100 and SM103: the 2-CTA
    forward and other architectures keep a single call.
    """
    if not _FA4_ONE_CTA or causal or q.size(0) != 1 or q.size(2) != k.size(2) or not q.is_cuda:
        return 0
    # FA4 overrides a requested split count when the value head dimension differs from the query's.
    if v.size(3) != q.size(3):
        return 0
    # FA4 serves head dimensions above 128 with kernels that have other key-length and split rules.
    if q.size(3) > 128 or torch.cuda.get_device_capability(q.device) not in ((10, 0), (10, 3)):
        return 0
    rows = _FA4_SM100_QUERY_ROWS_PER_CTA
    seq_q = q.size(1)
    main_rows = seq_q - seq_q % rows
    if main_rows == 0 or main_rows == seq_q:
        return 0
    num_sms = torch.cuda.get_device_properties(q.device).multi_processor_count
    heads = q.size(2)
    # The measured cases: the heads fill at most half of the SMs, more than four key tiles.
    if 2 * heads > num_sms or k.size(1) < _FA4_MIN_KEY_ROWS_TO_SPLIT:
        return 0
    main_blocks = heads * (main_rows // rows)
    rounds_main = -(-main_blocks // num_sms)
    rounds_single = -(-(main_blocks + heads) // num_sms)
    return main_rows if rounds_main < rounds_single else 0


def _call_fa4(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    softmax_scale: float,
    causal: bool,
    seqused_k: torch.Tensor | None,
    out: torch.Tensor | None = None,
    num_splits: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    output, lse, *_ = _flash_attn_fwd(
        q,
        k,
        v,
        seqused_k=seqused_k,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size_left=None,
        window_size_right=None,
        learnable_sink=None,
        softcap=0.0,
        pack_gqa=None,
        mask_mod=None,
        block_sparse_tensors=None,
        return_lse=True,
        num_splits=num_splits,
        out=out,
    )
    return output, lse


@torch.compiler.disable
def _run_fa4(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    softmax_scale: float,
    causal: bool,
    seqused_k: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if _flash_attn_fwd is None:
        raise ImportError(
            f"FlashAttention 4 is not available. Import error: {_flash_attn_fwd_import_error}"
        ) from _flash_attn_fwd_import_error
    main_rows = _tail_split_rows(q, k, v, causal)
    if main_rows == 0:
        return _call_fa4(q, k, v, softmax_scale, causal, seqused_k)
    # Batch 1, so both row ranges of the output are contiguous views, as are q's if q is contiguous.
    output = q.new_empty(q.size(0), q.size(1), q.size(2), v.size(3))
    _, lse_main = _call_fa4(
        q[:, :main_rows], k, v, softmax_scale, causal, seqused_k, out=output[:, :main_rows]
    )
    # The tail always passes key lengths, so padded and pad-free prompts share its two split-KV
    # kernels (tails of up to 128 rows, longer tails) instead of each compiling its own.
    tail_lengths = seqused_k
    if tail_lengths is None:
        tail_lengths = torch.full((q.size(0),), k.size(1), dtype=torch.int32, device=q.device)
    _, lse_tail = _call_fa4(
        q[:, main_rows:],
        k,
        v,
        softmax_scale,
        causal,
        tail_lengths,
        out=output[:, main_rows:],
        num_splits=_FA4_TAIL_KEY_SPLITS,
    )
    return output, torch.cat((lse_main, lse_tail), dim=-1)


class FlashAttention4(OpWrapper):
    """FA4 on NHD queries and KV with optional per-sample valid KV lengths.

    Returns NHD output in the query dtype and FP32 logsumexp in [B, Hq, Sq].
    Causal masking aligns the last query with the last valid key.
    """

    ARCHS = frozenset({Arch.SM_100})
    CELLS = (
        Cell(
            "BF16 self-attention with padded keys",
            dict(
                dtype=torch.bfloat16,
                sq=67,
                sk=67,
                hq=4,
                hk=4,
                dim=128,
                lengths=(49, 63),
                causal=False,
            ),
        ),
        Cell(
            "FP16 causal cross-attention with GQA",
            dict(dtype=torch.float16, sq=11, sk=27, hq=4, hk=2, dim=64, lengths=None, causal=True),
        ),
        Cell(
            "unmasked BF16 prefill",
            dict(
                dtype=torch.bfloat16, sq=17, sk=17, hq=2, hk=2, dim=64, lengths=None, causal=False
            ),
        ),
    )

    def key_padding(self) -> KeyPadding:
        return KeyPadding.PREFIX

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        softmax_scale: float,
        causal: bool = False,
        seqused_k: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            q.dtype not in (torch.float16, torch.bfloat16)
            or q.dtype != k.dtype
            or q.dtype != v.dtype
        ):
            raise ValueError("FA4 requires matching FP16 or BF16 Q/K/V tensors.")
        return _run_fa4(q, k, v, softmax_scale, causal, seqused_k)

    def reference(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        softmax_scale: float,
        causal: bool = False,
        seqused_k: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        queries_per_kv = q.size(2) // k.size(2)
        qh = q.transpose(1, 2).double()
        kh = k.transpose(1, 2).double().repeat_interleave(queries_per_kv, dim=1)
        vh = v.transpose(1, 2).double().repeat_interleave(queries_per_kv, dim=1)
        scores = (qh @ kh.transpose(-1, -2)) * softmax_scale
        positions = torch.arange(k.size(1), device=q.device)
        if seqused_k is not None:
            scores = scores.masked_fill(positions >= seqused_k[:, None, None, None], -torch.inf)
        if causal:
            lengths = k.size(1) if seqused_k is None else seqused_k[:, None, None, None]
            query_rows = torch.arange(q.size(1), device=q.device)[:, None]
            scores = scores.masked_fill(positions > query_rows + lengths - q.size(1), -torch.inf)
        output = (scores.softmax(-1).nan_to_num() @ vh).transpose(1, 2)
        return output.to(q.dtype), scores.logsumexp(-1).float()

    def is_valid(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        softmax_scale: float,
        causal: bool = False,
        seqused_k: torch.Tensor | None = None,
    ) -> None:
        assert q.device == k.device == v.device
        if seqused_k is not None:
            assert seqused_k.device == q.device
            assert ((seqused_k >= 0) & (seqused_k <= k.size(1))).all(), (
                "valid key lengths must fit the KV sequence"
            )


flash_attention_4 = FlashAttention4()
