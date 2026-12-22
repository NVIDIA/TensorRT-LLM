# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Engram n-gram hashing over the per-request compressed-token history."""

import functools

import cutlass
import cutlass.cute as cute
import torch

try:
    from cuda.bindings import driver as cuda
except ImportError:
    from cuda import cuda

Int32, Int64, Uint8 = cutlass.Int32, cutlass.Int64, cutlass.Uint8


# The dense refresh and TP staging paths fit one CTA. Ring refresh can launch multiple CTAs.
DECODE_REFRESH_MAX_ROWS = 64


# See EngramHashProvider._history for the tagged cell layout.
@cute.jit
def _load_history(history: cute.Tensor, row: Int64, position: Int64, dead: Int64) -> Int64:
    columns = Int64(history.shape[1])
    value = dead
    if cutlass.const_expr(history.element_type == Int64):
        if position >= 0:
            cell = history[row, position & (columns - Int64(1))]
            if (cell >> Int64(32)) == position:
                value = Int64(Int32(cell))
    else:
        if (position >= 0) & (position < columns):
            value = Int64(history[row, position])
    return value


@cute.jit
def _store_history(history: cute.Tensor, row: Int64, position: Int64, compressed: Int64) -> None:
    columns = Int64(history.shape[1])
    if cutlass.const_expr(history.element_type == Int64):
        if position >= 0:
            cell = (position << Int64(32)) | (compressed & Int64(0xFFFFFFFF))
            history[row, position & (columns - Int64(1))] = cell
    else:
        target = position
        if target < 0:
            target = target + columns
        if (target >= 0) & (target < columns):
            history[row, target] = Int32(compressed)


class EngramDecodeHashKernel:
    """Hash each token's n-grams against ``history[row, position - offset]``.

    Grid ``y`` selects the n-gram order, so each head has a constant modulus.
    With ``read_current_history``, the kernel reads the IDs that the caller scattered.
    Otherwise, the kernel looks up each ID and order zero can write it to history.
    Output rows past ``num_tokens`` are zero.
    """

    num_threads = 32

    def __init__(
        self,
        moduli: tuple[tuple[int, ...], ...],
        pad_id: int,
        dead: int,
        write_history: bool,
        read_current_history: bool,
        has_mask: bool,
    ):
        self.moduli = moduli
        self.max_ngram = len(moduli) + 1
        self.n_head = len(moduli[0])
        self.pad_id = pad_id
        self.dead = dead
        self.write_history = write_history
        self.read_current_history = read_current_history
        self.has_mask = has_mask

    @cute.jit
    def __call__(
        self,
        input_ids: cute.Tensor,
        positions: cute.Tensor,
        rows: cute.Tensor,
        token_mask: cute.Tensor | None,
        lookup: cute.Tensor,
        history: cute.Tensor,
        multipliers: cute.Tensor,
        output: cute.Tensor,
        num_tokens: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            input_ids, positions, rows, token_mask, lookup, history, multipliers, output, num_tokens
        ).launch(
            grid=[
                (output.shape[0] + self.num_threads - 1) // self.num_threads,
                self.max_ngram - 1,
                1,
            ],
            block=[self.num_threads, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        input_ids: cute.Tensor,
        positions: cute.Tensor,
        rows: cute.Tensor,
        token_mask: cute.Tensor | None,
        lookup: cute.Tensor,
        history: cute.Tensor,
        multipliers: cute.Tensor,
        output: cute.Tensor,
        num_tokens: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        cta, order, _ = cute.arch.block_idx()
        token = cta * self.num_threads + tidx
        if token < output.shape[0]:
            if token < num_tokens:
                position = Int64(positions[token])
                row = Int64(rows[token])
                compressed = Int64(self.dead)
                if cutlass.const_expr(self.read_current_history):
                    compressed = _load_history(history, row, position, Int64(self.dead))
                else:
                    raw = Int64(input_ids[token])
                    if raw < 0:
                        raw = Int64(0)
                    if raw > Int64(lookup.shape[0] - 1):
                        raw = Int64(lookup.shape[0] - 1)
                    compressed = Int64(lookup[raw])
                    if cutlass.const_expr(self.has_mask):
                        if Uint8(token_mask[token]) == 0:
                            compressed = Int64(self.dead)
                    # History stores int32, so hash the truncated value.
                    compressed = Int64(Int32(compressed))
                if cutlass.const_expr(self.write_history):
                    if order == 0:
                        _store_history(history, row, position, compressed)

                blocked = (position < 0) | (compressed == self.dead)
                source = compressed
                if blocked:
                    source = Int64(self.pad_id)
                mix = source * Int64(multipliers[0])
                for offset in cutlass.range_constexpr(1, self.max_ngram):
                    if order >= offset - 1:
                        previous = position - offset
                        source = _load_history(history, row, previous, Int64(self.dead))
                        blocked = blocked | (previous < 0) | (source == self.dead)
                        if blocked:
                            source = Int64(self.pad_id)
                        mix = mix ^ (source * Int64(multipliers[offset]))
                        if order == offset - 1:
                            self.store_hashes(output, token, mix, offset - 1)
            else:
                for head in cutlass.range_constexpr(self.n_head):
                    output[token, order * self.n_head + head] = Int64(0)

    @cute.jit
    def store_hashes(self, output: cute.Tensor, token: Int32, mix: Int64, order: cutlass.Constexpr):
        """PyTorch's nonnegative ``mix % modulus`` for each head of one n-gram order."""
        for head in cutlass.range_constexpr(self.n_head):
            remainder = mix % Int64(self.moduli[order][head])
            if remainder < 0:
                remainder = remainder + self.moduli[order][head]
            output[token, order * self.n_head + head] = remainder


class EngramDecodeRefreshKernel:
    """Refresh all layers in one launch. Keep dependent tokens in the same CTA."""

    def __init__(
        self,
        moduli: tuple[tuple[tuple[int, ...], ...], ...],
        pad_id: int,
        dead: int,
        has_mask: bool,
        single_token: bool,
    ):
        """Configure the scatter and hash launch.

        Args:
            moduli: Hash moduli by layer, order and head.
            pad_id: Replacement for missing history.
            dead: Sentinel for masked or absent tokens.
            has_mask: Read the input token mask.
            single_token: Each token owns a distinct row. Only this case can omit the CTA barrier.
        """
        self.moduli = moduli
        self.layers = len(moduli)
        self.max_ngram = len(moduli[0]) + 1
        self.n_head = len(moduli[0][0])
        self.pad_id = pad_id
        self.dead = dead
        self.has_mask = has_mask
        self.num_threads = DECODE_REFRESH_MAX_ROWS
        self.single_token = single_token
        # Independent tokens can split the per-head remainders across orders.
        self.order_blocks = self.max_ngram - 1 if single_token else 1

    @cute.jit
    def __call__(
        self,
        input_ids: cute.Tensor,
        positions: cute.Tensor,
        rows: cute.Tensor,
        token_mask: cute.Tensor | None,
        lookup: cute.Tensor,
        history: cute.Tensor,
        multipliers: cute.Tensor,
        outputs: cute.Tensor,
        num_tokens: Int32,
        tokens_per_cta: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            input_ids,
            positions,
            rows,
            token_mask,
            lookup,
            history,
            multipliers,
            outputs,
            num_tokens,
            tokens_per_cta,
        ).launch(
            grid=[
                (outputs.shape[1] + tokens_per_cta - 1) // tokens_per_cta,
                self.order_blocks,
                1,
            ],
            block=[self.num_threads, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        input_ids: cute.Tensor,
        positions: cute.Tensor,
        rows: cute.Tensor,
        token_mask: cute.Tensor | None,
        lookup: cute.Tensor,
        history: cute.Tensor,
        multipliers: cute.Tensor,
        outputs: cute.Tensor,
        num_tokens: Int32,
        tokens_per_cta: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        cta, order, _ = cute.arch.block_idx()
        token = cta * tokens_per_cta + tidx
        compressed = Int64(self.dead)
        position = Int64(-1)
        row = Int64(0)
        if (tidx < tokens_per_cta) & (token < num_tokens):
            position = Int64(positions[token])
            row = Int64(rows[token])
            raw = Int64(input_ids[token])
            if raw < 0:
                raw = Int64(0)
            if raw > Int64(lookup.shape[0] - 1):
                raw = Int64(lookup.shape[0] - 1)
            compressed = Int64(lookup[raw])
            if cutlass.const_expr(self.has_mask):
                if Uint8(token_mask[token]) == 0:
                    compressed = Int64(self.dead)
            compressed = Int64(Int32(compressed))
            if order == 0:
                _store_history(history, row, position, compressed)

        # Draft tokens and repeated padding IDs must see the completed scatter.
        if cutlass.const_expr(not self.single_token):
            cute.arch.sync_threads()
        if (tidx < tokens_per_cta) & (token < outputs.shape[1]):
            if token < num_tokens:
                if cutlass.const_expr(not self.single_token):
                    compressed = _load_history(history, row, position, Int64(self.dead))
                # All layers use the same masked prefix. Keep it in registers.
                prefix = cute.make_rmem_tensor((self.max_ngram,), Int64)
                blocked = (position < 0) | (compressed == self.dead)
                if blocked:
                    compressed = Int64(self.pad_id)
                prefix[0] = compressed
                for offset in cutlass.range_constexpr(1, self.max_ngram):
                    source = _load_history(history, row, position - offset, Int64(self.dead))
                    blocked = blocked | (source == self.dead)
                    if blocked:
                        source = Int64(self.pad_id)
                    prefix[offset] = source
                for layer in cutlass.range_constexpr(self.layers):
                    mix = prefix[0] * Int64(multipliers[layer, 0])
                    for offset in cutlass.range_constexpr(1, self.max_ngram):
                        mix = mix ^ (prefix[offset] * Int64(multipliers[layer, offset]))
                        if order == (offset - 1) % self.order_blocks:
                            for head in cutlass.range_constexpr(self.n_head):
                                modulus = self.moduli[layer][offset - 1][head]
                                remainder = mix % Int64(modulus)
                                if remainder < 0:
                                    remainder = remainder + modulus
                                outputs[layer, token, (offset - 1) * self.n_head + head] = remainder
            elif order == 0:
                for layer in cutlass.range_constexpr(self.layers):
                    for column in cutlass.range_constexpr((self.max_ngram - 1) * self.n_head):
                        outputs[layer, token, column] = Int64(0)


EngramDecodeHashKernel.kernel.set_name_prefix(
    EngramDecodeHashKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)
EngramDecodeRefreshKernel.kernel.set_name_prefix(
    EngramDecodeRefreshKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


_INDEX_DTYPES = {torch.int32: Int32, torch.int64: Int64}


@functools.cache
def compile_engram_decode_hash(
    moduli: tuple[tuple[int, ...], ...],
    pad_id: int,
    dead: int,
    write_history: bool,
    read_current_history: bool,
    has_mask: bool,
    ids_dtype: torch.dtype,
    positions_dtype: torch.dtype,
    use_ring_history: bool = False,
):
    """Compile one layer's hash.

    Args:
        moduli: Hash moduli by order and head.
        pad_id: Replacement for missing history.
        dead: Sentinel for masked or absent tokens.
        write_history: Write each independent token to its row.
        read_current_history: Read the current token from a completed scatter.
        has_mask: Read a uint8 mask for the input tokens.
        ids_dtype: Token ID type.
        positions_dtype: Absolute position type.
        use_ring_history: Use tagged int64 cells in power-of-two rows instead of dense int32 IDs.
    """
    tokens = cute.sym_int()
    input_ids = cute.runtime.make_fake_compact_tensor(
        _INDEX_DTYPES[ids_dtype], (tokens,), stride_order=(0,)
    )
    positions = cute.runtime.make_fake_compact_tensor(
        _INDEX_DTYPES[positions_dtype], (tokens,), stride_order=(0,)
    )
    rows = cute.runtime.make_fake_compact_tensor(Int64, (tokens,), stride_order=(0,))
    token_mask = (
        cute.runtime.make_fake_compact_tensor(Uint8, (tokens,), stride_order=(0,))
        if has_mask
        else None
    )
    lookup = cute.runtime.make_fake_compact_tensor(Int64, (cute.sym_int(),), stride_order=(0,))
    history = cute.runtime.make_fake_compact_tensor(
        Int64 if use_ring_history else Int32, (cute.sym_int(), cute.sym_int()), stride_order=(1, 0)
    )
    multipliers = cute.runtime.make_fake_compact_tensor(
        Int64, (len(moduli) + 1,), stride_order=(0,)
    )
    output = cute.runtime.make_fake_compact_tensor(
        Int64, (cute.sym_int(), len(moduli) * len(moduli[0])), stride_order=(1, 0)
    )
    kernel = EngramDecodeHashKernel(
        moduli, pad_id, dead, write_history, read_current_history, has_mask
    )
    return cute.compile(
        kernel,
        input_ids,
        positions,
        rows,
        token_mask,
        lookup,
        history,
        multipliers,
        output,
        Int32(0),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--opt-level 2 --enable-tvm-ffi",
    )


@functools.cache
def compile_engram_decode_refresh(
    moduli: tuple[tuple[tuple[int, ...], ...], ...],
    pad_id: int,
    dead: int,
    has_mask: bool,
    ids_dtype: torch.dtype,
    positions_dtype: torch.dtype,
    use_ring_history: bool = False,
    *,
    single_token: bool,
):
    """Compile one scatter and hash kernel for all request lengths.

    Pass the live token count and ``tokens_per_cta`` as the last two runtime arguments.
    The latter must be in [1, 64]. Each CTA must contain all tokens sharing a history row.
    For uniform drafts in multiple CTAs, use a multiple of the draft length.

    Args:
        moduli: Hash moduli by layer, order and head.
        pad_id: Replacement for missing history.
        dead: Sentinel for masked or absent tokens.
        has_mask: Read a uint8 mask for the input tokens.
        ids_dtype: Token ID type.
        positions_dtype: Absolute position type.
        use_ring_history: Use tagged int64 cells in power-of-two rows instead of dense int32 IDs.
        single_token: Each token owns a distinct row and can hash without a CTA barrier.
    """
    tokens = cute.sym_int()
    input_ids = cute.runtime.make_fake_compact_tensor(
        _INDEX_DTYPES[ids_dtype], (tokens,), stride_order=(0,)
    )
    positions = cute.runtime.make_fake_compact_tensor(
        _INDEX_DTYPES[positions_dtype], (tokens,), stride_order=(0,)
    )
    rows = cute.runtime.make_fake_compact_tensor(Int64, (tokens,), stride_order=(0,))
    token_mask = (
        cute.runtime.make_fake_compact_tensor(Uint8, (tokens,), stride_order=(0,))
        if has_mask
        else None
    )
    lookup = cute.runtime.make_fake_compact_tensor(Int64, (cute.sym_int(),), stride_order=(0,))
    history = cute.runtime.make_fake_compact_tensor(
        Int64 if use_ring_history else Int32, (cute.sym_int(), cute.sym_int()), stride_order=(1, 0)
    )
    layers, orders, heads = len(moduli), len(moduli[0]), len(moduli[0][0])
    multipliers = cute.runtime.make_fake_compact_tensor(
        Int64, (layers, orders + 1), stride_order=(1, 0)
    )
    outputs = cute.runtime.make_fake_compact_tensor(
        Int64, (layers, cute.sym_int(), orders * heads), stride_order=(2, 1, 0)
    )
    return cute.compile(
        EngramDecodeRefreshKernel(moduli, pad_id, dead, has_mask, single_token),
        input_ids,
        positions,
        rows,
        token_mask,
        lookup,
        history,
        multipliers,
        outputs,
        Int32(0),
        Int32(DECODE_REFRESH_MAX_ROWS),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--opt-level 2 --enable-tvm-ffi",
    )
