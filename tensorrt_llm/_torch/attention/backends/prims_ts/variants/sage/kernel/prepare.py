# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Prepare the Sage scales of a dense or block-sparse plan ahead of attention.

The plan's scales are gathered into one buffer in the order the attention
kernel reads them (``_SageScaleLayout``): per sequence (batch entry and KV
head) the ``sfK`` atoms of the K tokens and of a proxy plan's block
summaries, the ``sfQ`` rows of the Q tiles, then the ``sfV`` row and, with a
V mean, the ``v_mean`` row. This kernel reads the flat ``q_scale``,
``k_scale`` and ``k_summary_scale`` tensors and the ``[B, Hkv, D]``
``v_scale`` and ``v_mean`` tensors; one thread writes one float4 of the
buffer.
"""

from dataclasses import dataclass

import cutlass
import cutlass.cute as cute
from cuda.bindings import driver as cuda_drv
from cutlass.experimental import primitives as prims

from flashinfer.utils import ceil_div

from ..config import sage_log2_block_size
from .index import load_sage_flat_scale
from ..layout import FLOAT4_WORDS, SAGE_ATOM_TOKENS, SageKSection, SageScaleLayout

THREADS_PER_CTA = 128


@dataclass
class KSectionSource:
    """One K section's atom geometry and source scales, as a float4 writer reads them.

    The dataclass is not frozen because the writer selects one of the two
    sections inside a traced branch, where the DSL rebuilds a frozen
    dataclass as a proxy.
    """

    # Float4s of one atom.
    atom_float4s: cutlass.Int32
    # Tokens from one word's token to the next word's.
    tokens_per_word: cutlass.Int32
    # Words of an atom that hold scales; the rest are zero padding.
    words_per_atom: cutlass.Int32
    # log2 of the source tensor's block size.
    log2_block: cutlass.Int32
    # Base address and per-head slot count of the flat source tensor.
    scale_addr: cutlass.Int64
    head_stride: cutlass.Int32
    # Tokens of the section: K tokens, or block summaries.
    length: cutlass.Int32

    @staticmethod
    def create(section: SageKSection, scales: cute.Tensor) -> "KSectionSource":
        return KSectionSource(
            atom_float4s=cutlass.Int32(section.atom_float4s),
            tokens_per_word=cutlass.Int32(section.tokens_per_word),
            words_per_atom=cutlass.Int32(section.words_per_atom),
            log2_block=cutlass.Int32(sage_log2_block_size(section.source_block_size)),
            scale_addr=scales.iterator.toint(),
            head_stride=cutlass.Int32(scales.shape[1]),
            length=cutlass.Int32(section.length),
        )


class PrepareSageScales:
    """Write a Sage plan's prepared scales from its flat scale tensors.

    Serves the decode and the context kernels: the layout fixes the Q row
    order, the K sections and the V rows.

    The buffer covers ``batch_size * num_kv_heads`` sequences
    (``_SageScaleLayout``); the grid gives each of its float4s one thread.
    The kernel is the first launch of a run on the plan's stream. Attention
    follows it directly in a context plan or a dense ``BlockSparseTSWrapper``
    plan; a block-sparse plan launches its route prepare in between.

    ``enable_pdl`` (part of the compiled kernel) launches the kernel with
    programmatic dependent launch (PDL): every thread waits for the
    preceding grid before it reads the source scales or writes the buffer,
    and each CTA releases the dependent grid after its stores. A plan
    compiles attention, and a block-sparse plan its route prepare, with the
    same flag. Under PDL the route prepare waits in-kernel for the grid
    launched before it ahead of its first global access, and attention ahead
    of its first read of memory an earlier grid may write, so attention reads
    a complete buffer; without PDL every launch is stream ordered.
    """

    def __init__(
        self,
        *,
        layout: SageScaleLayout,
        num_kv_heads: int,
        enable_pdl: bool = False,
    ) -> None:
        self.layout = layout
        self.num_kv_heads = num_kv_heads
        self.sequence_float4s = layout.sequence_words // FLOAT4_WORDS
        self.enable_pdl = enable_pdl

    @cute.jit
    def __call__(
        self,
        q_scale: cute.Tensor,
        k_scale: cute.Tensor,
        k_summary_scale: cute.Tensor | None,
        v_scale: cute.Tensor,
        v_mean: cute.Tensor | None,
        scales: cute.Tensor,
        stream: cuda_drv.CUstream,
    ) -> None:
        # The buffer's float4 count follows the run's batch size.
        num_float4s = scales.shape[0] // FLOAT4_WORDS
        self.kernel(q_scale, k_scale, k_summary_scale, v_scale, v_mean, scales).launch(
            grid=[ceil_div(num_float4s, THREADS_PER_CTA), 1, 1],
            block=[THREADS_PER_CTA, 1, 1],
            stream=stream,
            use_pdl=self.enable_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        q_scale: cute.Tensor,
        k_scale: cute.Tensor,
        k_summary_scale: cute.Tensor | None,
        v_scale: cute.Tensor,
        v_mean: cute.Tensor | None,
        scales: cute.Tensor,
    ) -> None:
        """Write this thread's float4 of a K section, the Q rows or the V rows, if any."""

        if cutlass.const_expr(self.enable_pdl):
            # The preceding grid may write the source scales or still read
            # the buffer this kernel overwrites.
            prims.griddepcontrol(kind=prims.GridDepAction.WAIT)
        thread_idx, _, _ = cute.arch.thread_idx()
        block_idx, _, _ = cute.arch.block_idx()
        float4_idx = block_idx * cutlass.Int32(THREADS_PER_CTA) + thread_idx
        if float4_idx < cutlass.Int32(scales.shape[0] // FLOAT4_WORDS):
            sequence_idx = float4_idx // cutlass.Int32(self.sequence_float4s)
            float4_in_sequence = float4_idx - sequence_idx * cutlass.Int32(
                self.sequence_float4s
            )
            batch_idx = sequence_idx // cutlass.Int32(self.num_kv_heads)
            head_idx = sequence_idx - batch_idx * cutlass.Int32(self.num_kv_heads)
            q_rows_first_float4 = cutlass.Int32(
                self.layout.q_rows.word_offset // FLOAT4_WORDS
            )
            v_rows_first_float4 = cutlass.Int32(
                self.layout.v_rows.word_offset // FLOAT4_WORDS
            )
            if float4_in_sequence >= v_rows_first_float4:
                write_v_float4(
                    v_scale,
                    v_mean,
                    scales,
                    float4_idx,
                    self.layout,
                    sequence_idx=sequence_idx,
                    float4_in_section=float4_in_sequence - v_rows_first_float4,
                )
            elif float4_in_sequence < q_rows_first_float4:
                write_k_float4(
                    k_scale,
                    k_summary_scale,
                    scales,
                    float4_idx,
                    self.layout,
                    batch_idx=batch_idx,
                    head_idx=head_idx,
                    float4_in_sequence=float4_in_sequence,
                )
            else:
                write_q_float4(
                    q_scale,
                    scales,
                    float4_idx,
                    self.layout,
                    batch_idx=batch_idx,
                    kv_head_idx=head_idx,
                    float4_in_section=float4_in_sequence - q_rows_first_float4,
                )
        if cutlass.const_expr(self.enable_pdl):
            cute.arch.sync_threads()
            prims.griddepcontrol(kind=prims.GridDepAction.LAUNCH_DEPENDENTS)


@cute.jit
def store_float4(
    scales: cute.Tensor, float4_idx: cutlass.Int32, words: cutlass.Array
) -> None:
    """Store four words as float4 ``float4_idx`` of the prepared scales."""

    float4_ptr = cutlass.inttoptr(
        scales.iterator.toint()
        + cutlass.Int64(float4_idx) * cutlass.Int64(FLOAT4_WORDS * 4),
        mem_space=1,
        dtype=cutlass.Float32,
    )
    float4_ptr.store(
        words.data_ptr().load(count=FLOAT4_WORDS, alignment=4),
        alignment=FLOAT4_WORDS * 4,
    )


@cute.jit
def write_k_float4(
    k_scale: cute.Tensor,
    k_summary_scale: cute.Tensor | None,
    scales: cute.Tensor,
    float4_idx: cutlass.Int32,
    layout: cutlass.Constexpr[SageScaleLayout],
    *,
    batch_idx: cutlass.Int32,
    head_idx: cutlass.Int32,
    float4_in_sequence: cutlass.Int32,
) -> None:
    """Write float4 ``float4_idx`` of the buffer: four words of one K atom.

    ``float4_in_sequence`` places the float4 in the sequence's K sections:
    the K tokens from ``k_scale``, or the block summaries from
    ``k_summary_scale`` behind them. Word ``w`` of an atom is the section's
    scale of the atom's token ``w * tokens_per_word``; a token past the
    section's length takes the last scale, and padding words are zero.
    """

    section = KSectionSource.create(layout.k_tokens, k_scale)
    float4_in_section = float4_in_sequence
    if cutlass.const_expr(layout.summaries is not None):
        summaries_first_float4 = layout.summaries.word_offset // FLOAT4_WORDS
        if float4_in_sequence >= cutlass.Int32(summaries_first_float4):
            section = KSectionSource.create(layout.summaries, k_summary_scale)
            float4_in_section = float4_in_sequence - cutlass.Int32(
                summaries_first_float4
            )
    atom_idx = float4_in_section // section.atom_float4s
    first_word = (float4_in_section - atom_idx * section.atom_float4s) * cutlass.Int32(
        FLOAT4_WORDS
    )

    words = cutlass.Array(
        cutlass.Float32, FLOAT4_WORDS, space=cutlass.AddressSpace.rmem
    )
    for elem in cutlass.range_constexpr(FLOAT4_WORDS):
        word = first_word + cutlass.Int32(elem)
        words[elem] = cutlass.Float32(0.0)
        # Only a two-word atom pads, and it is a single float4.
        if word < section.words_per_atom:
            words[elem] = load_sage_flat_scale(
                section.scale_addr,
                section.head_stride,
                head_idx=head_idx,
                batch_idx=batch_idx,
                seq_len=section.length,
                token_idx=atom_idx * cutlass.Int32(SAGE_ATOM_TOKENS)
                + word * section.tokens_per_word,
                log2_block=section.log2_block,
            )
    store_float4(scales, float4_idx, words)


@cute.jit
def write_q_float4(
    q_scale: cute.Tensor,
    scales: cute.Tensor,
    float4_idx: cutlass.Int32,
    layout: cutlass.Constexpr[SageScaleLayout],
    *,
    batch_idx: cutlass.Int32,
    kv_head_idx: cutlass.Int32,
    float4_in_section: cutlass.Int32,
) -> None:
    """Write float4 ``float4_idx`` of the buffer: four rows of one Q tile.

    ``float4_in_section`` places the float4 in the sequence's Q rows. Row
    ``r`` of the tile takes the Q scale of the token and Q head the section's
    row order maps it to (``_SageQSection.row_token_and_head``);
    ``load_sage_flat_scale`` gives a token past the sequence's end the last token's.
    """

    q_rows = layout.q_rows
    tile_float4s = cutlass.Int32(q_rows.rows_per_tile // FLOAT4_WORDS)
    tile_idx = float4_in_section // tile_float4s
    first_row = (float4_in_section - tile_idx * tile_float4s) * cutlass.Int32(
        FLOAT4_WORDS
    )
    heads_q_per_kv = cutlass.Int32(q_rows.heads_q_per_kv)
    words = cutlass.Array(
        cutlass.Float32, FLOAT4_WORDS, space=cutlass.AddressSpace.rmem
    )
    for elem in cutlass.range_constexpr(FLOAT4_WORDS):
        q_token_idx, local_head_idx = q_rows.row_token_and_head(
            tile_idx, first_row + cutlass.Int32(elem)
        )
        words[elem] = load_sage_flat_scale(
            q_scale.iterator.toint(),
            cutlass.Int32(q_scale.shape[1]),
            head_idx=kv_head_idx * heads_q_per_kv + local_head_idx,
            batch_idx=batch_idx,
            seq_len=cutlass.Int32(q_rows.seq_len_q),
            token_idx=q_token_idx,
            log2_block=cutlass.Int32(sage_log2_block_size(q_rows.q_block_size)),
        )
    store_float4(scales, float4_idx, words)


@cute.jit
def write_v_float4(
    v_scale: cute.Tensor,
    v_mean: cute.Tensor | None,
    scales: cute.Tensor,
    float4_idx: cutlass.Int32,
    layout: cutlass.Constexpr[SageScaleLayout],
    *,
    sequence_idx: cutlass.Int32,
    float4_in_section: cutlass.Int32,
) -> None:
    """Write float4 ``float4_idx`` of the buffer: four channels of one V row.

    ``float4_in_section`` places the float4 in the sequence's V rows: the
    ``sfV`` row, copied from the sequence's row of ``v_scale``, or the
    ``v_mean`` row behind it, copied from ``v_mean``.
    """

    v_rows = layout.v_rows
    row_float4s = cutlass.Int32(v_rows.headdim // FLOAT4_WORDS)
    source_addr = v_scale.iterator.toint()
    float4_in_row = float4_in_section
    if cutlass.const_expr(v_rows.has_mean):
        if float4_in_section >= row_float4s:
            source_addr = v_mean.iterator.toint()
            float4_in_row = float4_in_section - row_float4s
    source_ptr = cutlass.inttoptr(
        source_addr
        + cutlass.Int64(sequence_idx * row_float4s + float4_in_row)
        * cutlass.Int64(FLOAT4_WORDS * 4),
        mem_space=1,
        dtype=cutlass.Float32,
    )
    words = cutlass.Array(
        cutlass.Float32, FLOAT4_WORDS, space=cutlass.AddressSpace.rmem
    )
    loaded = source_ptr.load(count=FLOAT4_WORDS, alignment=FLOAT4_WORDS * 4)
    for elem in cutlass.range_constexpr(FLOAT4_WORDS):
        words[elem] = cutlass.Float32(loaded[elem])
    store_float4(scales, float4_idx, words)


__all__ = ["PrepareSageScales"]
