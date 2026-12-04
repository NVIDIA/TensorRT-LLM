# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the ple_ngram_embed catalog entry.

Integer bookkeeping plus a one-rounding dequantize, so gated bitwise -- the
embedding and the whole published pool -- against the entry's reference, which
is the scalar references of `ngram_token_history` and `ngram_hash` and a
float64 gather-and-scale. Beyond the cells: the `query_start_loc` length guard
and graph capture at the note's replay cells.

`TARGET_CELLS` holds the calls of the targets whose checkpoint geometry differs
from the entry's own cells, at that checkpoint's buffers and full table height.
"""

import importlib
import itertools
import mmap
import zlib
from types import SimpleNamespace

import pytest
import torch
from cuda.bindings import runtime as cudart

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.embedding.ngram_hash import (  # noqa: E501
    CKPT_HEAD_OFFSETS,
    CKPT_HEAD_VOCAB_SIZES,
    CKPT_MULTIPLIERS,
    ngram_hash,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.ple.ngram_token_history import (  # noqa: E501
    ngram_token_history,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.ple.ple_ngram_embed import (  # noqa: E501
    CKPT_EOS_TOKEN_ID,
    CKPT_HEAD_DIM,
    CKPT_SCALE,
    CKPT_TABLE_ROWS,
    ENGINE_SLOTS,
    TEP4_SLOTS,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.ple.ple_ngram_embed import (  # noqa: E501
    ple_ngram_embed as op,
)
from tensorrt_llm._utils import CUASSERT

_embed_module = importlib.import_module(
    "tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.ple.ple_ngram_embed"
)

__extra_import_path__ = ["../../../.."]
from _cells import certified_cells  # noqa: E402 — needs the path declared above
from _validating import certifying, validating  # noqa: E402,F401 — path above; fixture by name

assert torch.cuda.is_available(), "ple_ngram_embed requires a CUDA device"

DEV = "cuda"
EOS = CKPT_EOS_TOKEN_ID
VOCAB = 248320
FP8 = torch.float8_e4m3fn
#: Keeps the hosts alive for as long as the tables they back.
_HOSTS = []

#: qwen4_35b_a3b_bf16's PLE geometry: its `layers.1.ple.ple_embedding` buffers
#: (`layer_multipliers`, and `ngram_heads_vocab_sizes`, whose exclusive prefix sum is
#: `ngram_heads_offsets`) and its n-gram table, the 128 `ngram_embedding.shard_<i>` of
#: [1250028, 128] bf16 made one contiguous [160003584, 128]. The table has no scale: the target
#: passes a bf16 1.0, so the embedding is the gathered rows themselves.
QWEN4_35B_A3B_BF16 = SimpleNamespace(
    multipliers=(23703573157769, 20109073645365, 8052911324071),
    vocab=(
        10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
        10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339,
    ),
    head_dim=128,
    rows=128 * 1250028,
    dtype=torch.bfloat16,
    scale=1.0,
)  # fmt: skip
#: The n-gram context pool the stock manager allocates for it at the gates' settings
#: (max_batch_size 64, max_num_tokens 8192): `n-gram context [69, 2] (int64)` in the engine log.
QWEN4_35B_A3B_BF16_SLOTS = 69
_GEOMETRIES = {"qwen4_35b_a3b_bf16": QWEN4_35B_A3B_BF16}
#: Full-height host tables, built once per module: `{ckpt: _RegisteredHost}`.
_REGISTERED = {}


def _device_view(pointer: int, rows: int, cols: int, dtype: torch.dtype) -> torch.Tensor:
    """`[rows, cols]` of `dtype` over the host pages at `pointer`, through their device address.

    No public torch API views a pointer the caching allocator did not hand out; `|u1` because
    the array interface has no float8 typestr. The pointer's own attributes confirm that no
    byte of the view is in device memory.
    """
    itemsize = torch.empty(0, dtype=dtype).element_size()
    (device_pointer,) = CUASSERT(cudart.cudaHostGetDevicePointer(pointer, 0))
    interface = SimpleNamespace(
        __cuda_array_interface__={
            "shape": (rows, cols * itemsize),
            "typestr": "|u1",
            "data": (int(device_pointer), False),
            "version": 3,
            "strides": None,
        }
    )
    table = torch.as_tensor(interface, device=DEV).view(dtype)
    assert table.data_ptr() == int(device_pointer), "torch.as_tensor copied the host buffer"
    (attributes,) = CUASSERT(cudart.cudaPointerGetAttributes(table.data_ptr()))
    assert attributes.type == cudart.cudaMemoryType.cudaMemoryTypeHost, attributes.type
    assert table.shape == (rows, cols) and table.dtype == dtype
    return table


def _host_mapped(src: torch.Tensor) -> torch.Tensor:
    """A device view of `src`'s bytes in page-locked host memory.

    The stock engine's placement of the n-gram table under its PLE host offload
    (`Qwen4ExpPinnedHostEmbedding` in `tensorrt_llm/_torch/modules/qwen4_exp/ple.py`):
    a pinned CPU allocation reached through `cudaHostGetDevicePointer`, so the
    kernel gathers rows over the host link.
    """
    rows, cols = src.shape
    host = torch.empty(rows * cols * src.element_size(), dtype=torch.uint8, pin_memory=True)
    host.copy_(src.contiguous().view(torch.uint8).reshape(-1))
    _HOSTS.append(host)
    return _device_view(host.data_ptr(), rows, cols, src.dtype)


class _RegisteredHost:
    """Pageable host pages on transparent huge pages, registered (pinned and mapped) for the
    device: how the qwen4_exp targets hold a host-resident table at tp1. Not torch's pinned
    allocator, which rounds a 41 GB table up to 64 GiB. `cpu` is the CPU's view of the pages,
    `table` the device's."""

    def __init__(self, rows: int, cols: int, dtype: torch.dtype) -> None:
        nbytes = rows * cols * torch.empty(0, dtype=dtype).element_size()
        self._mapping = mmap.mmap(-1, nbytes, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        try:
            self._mapping.madvise(mmap.MADV_HUGEPAGE)
        except OSError:  # no transparent huge pages: slower gathers, the same bytes
            pass
        pages = torch.frombuffer(self._mapping, dtype=torch.uint8)
        self.pointer = pages.data_ptr()
        # cudaHostRegisterPortable | cudaHostRegisterMapped
        CUASSERT(cudart.cudaHostRegister(self.pointer, nbytes, 0x01 | 0x02))
        self.cpu = pages.view(dtype).view(rows, cols)
        self.table = _device_view(self.pointer, rows, cols, dtype)

    def release(self) -> None:
        torch.cuda.synchronize()
        pointer, self.pointer = self.pointer, 0
        if pointer:
            CUASSERT(cudart.cudaHostUnregister(pointer))


@pytest.fixture(scope="module", autouse=True)
def _release_registered_hosts():
    """Unregister the full-height host tables once this module's tests are done."""
    yield
    for host in _REGISTERED.values():
        host.release()
    _REGISTERED.clear()


def _scattered(n: int, pool_slots: int, g) -> list:
    """`n` distinct slots over the whole pool, both ends included; a lone
    sequence takes the last slot, the farthest row of the pool."""
    middle = (torch.randperm(pool_slots - 2, generator=g) + 1).tolist()
    slots = ([pool_slots - 1, 0] + middle)[:n]
    assert len(set(slots)) == n and max(slots) < pool_slots
    return slots


def _geometry(spec, g):
    """`(multipliers, vocab, offsets)` for the cell: the checkpoint's own over
    the full-height table, the checkpoint's multipliers over small stand-in head
    vocabularies otherwise."""
    if spec.get("table") == "ckpt":
        return CKPT_MULTIPLIERS, CKPT_HEAD_VOCAB_SIZES, CKPT_HEAD_OFFSETS
    mult = CKPT_MULTIPLIERS
    vocab = tuple(
        1000 + 7 * h + int(x)
        for h, x in enumerate(torch.randint(0, 50, (len(CKPT_HEAD_VOCAB_SIZES),), generator=g))
    )
    offsets, acc = [], 0
    for v in vocab:
        offsets.append(acc)
        acc += v
    return mult, vocab, tuple(offsets)


def _table(kind: str, rows: int, touched: torch.Tensor, g) -> torch.Tensor:
    if kind == "ckpt":
        table = torch.empty(CKPT_TABLE_ROWS, CKPT_HEAD_DIM, dtype=FP8, device=DEV)
        table[touched] = torch.randn(touched.numel(), CKPT_HEAD_DIM, generator=g).to(FP8).to(DEV)
        return table
    src = torch.randn(rows, CKPT_HEAD_DIM, generator=g).to(FP8)
    if kind == "host":
        return _host_mapped(src)
    return src.to(DEV)


def _ckpt_table(ckpt: str, kind: str, touched: torch.Tensor, g) -> torch.Tensor:
    """`ckpt`'s full-height table, `host` (registered host pages, built once per module) or
    `device`, with the rows the batch touches filled; the kernel reads no other row."""
    geometry = _GEOMETRIES[ckpt]
    values = torch.randn(touched.numel(), geometry.head_dim, generator=g).to(geometry.dtype)
    if kind == "device":
        table = torch.empty(geometry.rows, geometry.head_dim, dtype=geometry.dtype, device=DEV)
        table[touched] = values.to(DEV)
        return table
    assert kind == "host", kind
    if ckpt not in _REGISTERED:
        _REGISTERED[ckpt] = _RegisteredHost(geometry.rows, geometry.head_dim, geometry.dtype)
    host = _REGISTERED[ckpt]
    # Every launch that read the previous cell's rows has finished before the CPU rewrites them.
    torch.cuda.synchronize()
    host.cpu[touched.cpu()] = values
    return host.table


def _with_eos(x: torch.Tensor, density: float, g) -> torch.Tensor:
    if density > 0.0:
        x = torch.where(torch.rand(x.shape, generator=g) < density, torch.full_like(x, EOS), x)
    return x


def _build(spec, seed):
    g = torch.Generator().manual_seed(seed)
    lengths = spec["lengths"]
    geometry = _GEOMETRIES.get(spec.get("ckpt"))
    n = len(CKPT_MULTIPLIERS if geometry is None else geometry.multipliers)
    num_seqs = len(lengths)
    pool_slots = spec.get("pool_slots", num_seqs + 2)
    density = spec.get("eos_density", 0.0)
    ids = _with_eos(torch.randint(0, VOCAB, (sum(lengths),), generator=g), density, g)
    ids = ids.to(torch.int32).to(DEV)
    pool = _with_eos(torch.randint(0, VOCAB, (pool_slots, n - 1), generator=g), density, g).to(DEV)
    slots = _scattered(num_seqs, pool_slots, g) if pool_slots >= 64 else list(range(num_seqs))
    slots = torch.tensor(slots, dtype=torch.int32, device=DEV)
    carries = spec.get("carries")
    carries = None if carries is None else torch.tensor(carries, dtype=torch.bool, device=DEV)
    starts = [0]
    for length in lengths:
        starts.append(starts[-1] + length)
    qsl = torch.tensor(starts, dtype=torch.int64, device=DEV)
    if geometry is None:
        mult, vocab, offsets = _geometry(spec, g)
    else:
        mult, vocab = geometry.multipliers, geometry.vocab
        offsets = tuple(itertools.accumulate(vocab, initial=0))[:-1]
    mult = torch.tensor(mult, dtype=torch.int64, device=DEV)
    vocab = torch.tensor(vocab, dtype=torch.int64, device=DEV)
    offsets = torch.tensor(offsets, dtype=torch.int64, device=DEV)
    # The rows this batch touches, from the two scalar references, so that the
    # full-height table needs bytes only where they are read.
    seeded = torch.ones(num_seqs, dtype=torch.bool, device=DEV) if carries is None else carries
    window, _ = ngram_token_history.reference(ids, pool, slots, seeded, qsl, EOS, n)
    touched = ngram_hash.reference(window, mult, vocab, offsets, EOS, 1).reshape(-1)
    if geometry is None:
        rows = int(offsets[-1] + vocab[-1])
        table = _table(spec.get("table", "small"), rows, touched, g)
        scale = torch.tensor([CKPT_SCALE], dtype=torch.bfloat16, device=DEV).reshape(1, 1, 1)
    else:
        assert int(offsets[-1] + vocab[-1]) <= geometry.rows, "head vocabularies overrun the table"
        table = _ckpt_table(spec["ckpt"], spec["table"], touched, g)
        scale = torch.tensor([geometry.scale], dtype=geometry.dtype, device=DEV).reshape(1, 1, 1)
    max_rows = spec.get("max_rows", max(lengths))
    return [ids, pool, slots, carries, qsl, table, scale, mult, vocab, offsets, EOS, max_rows]


def _compare(out, ref) -> None:
    (emb, pool), (ref_emb, ref_pool) = out, ref
    assert emb.dtype == ref_emb.dtype and emb.shape == ref_emb.shape
    assert emb.is_contiguous()
    assert torch.equal(emb, ref_emb), (
        f"embedding differs at {(emb != ref_emb).any(-1).nonzero().flatten()[:8].tolist()}"
    )
    assert torch.equal(pool, ref_pool), "published pool differs"


def _qwen4_35b_a3b_bf16(lengths, table="host", **spec) -> dict:
    return dict(
        lengths=tuple(lengths),
        ckpt="qwen4_35b_a3b_bf16",
        table=table,
        pool_slots=QWEN4_35B_A3B_BF16_SLOTS,
        eos_density=0.05,
        **spec,
    )


# The calls each target makes, by target directory under `models/`, as its forward makes them:
# decode and verify with `has_initial_states` None and `max_rows` the rows per sequence, prefill
# and mixed steps with one flag per sequence (a context is fresh: no chunking, no block reuse) and
# `max_rows` the step's rows. The entry's own `CELLS` are the default target's.
TARGET_CELLS: dict[str, tuple[Cell, ...]] = {
    "qwen4_exp/qwen4_35b_a3b_bf16__sm_103__tp1": (
        Cell(
            why="qwen4_35b bf16 host: decode 1 x 1 row, the lone sequence on the last of 69 slots",
            spec=_qwen4_35b_a3b_bf16((1,)),
        ),
        Cell(
            why="qwen4_35b bf16 host: decode 64 x 1 row, the largest captured batch",
            spec=_qwen4_35b_a3b_bf16((1,) * 64),
        ),
        Cell(
            why="qwen4_35b bf16 host: MTP1 verify 64 x 2 rows (per-sequence form)",
            spec=_qwen4_35b_a3b_bf16((2,) * 64),
        ),
        Cell(
            why="qwen4_35b bf16 host: MTP3 verify 64 x 4 rows (per-sequence form)",
            spec=_qwen4_35b_a3b_bf16((4,) * 64),
        ),
        Cell(
            why="qwen4_35b bf16 host: prefill, one fresh 5120-token context (max_seq_len)",
            spec=_qwen4_35b_a3b_bf16((5120,), carries=(False,)),
        ),
        Cell(
            why="qwen4_35b bf16 host: envelope 8192 rows, 2 fresh contexts + 62 decode rows",
            spec=_qwen4_35b_a3b_bf16(
                (5120, 3010) + (1,) * 62,
                carries=(False, False) + (True,) * 62,
                max_rows=8192,
            ),
        ),
        Cell(
            why="qwen4_35b bf16 device-resident table: decode 64 x 1 row",
            spec=_qwen4_35b_a3b_bf16((1,) * 64, table="device"),
        ),
    ),
}

CELLS = certified_cells(op, TARGET_CELLS)


@pytest.mark.parametrize("cell", CELLS, ids=[c.why[:56] for c in CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — fixture by name
    certifying(op)
    args = _build(cell.spec, seed=zlib.crc32(cell.why.encode()))
    ref = op.reference(*args)
    pool_before = args[1].clone()
    out = op(*args)
    _compare((out, args[1]), ref)
    if cell.spec.get("table") == "host":
        assert args[1].data_ptr() != 0 and not torch.equal(args[1], pool_before)
    if "ckpt" in cell.spec:
        # A unit scale in the table's own dtype: the embedding is the gathered rows, bitwise.
        assert args[6].dtype == args[5].dtype and float(args[6]) == 1.0
        rows = _touched_rows(args, pool_before)
        assert torch.equal(out.view(-1, args[5].shape[1]), args[5][rows])


def _touched_rows(args, pool) -> torch.Tensor:
    """The table rows `args`' batch gathers from `pool` (the n-gram pool before the call
    publishes), `[tokens * heads]` in output order, from the scalar references."""
    ids, _, slots, carries, qsl, _, _, mult, vocab, offsets, eos, _ = args
    seeded = torch.ones_like(slots, dtype=torch.bool) if carries is None else carries
    window, _ = ngram_token_history.reference(ids, pool, slots, seeded, qsl, eos, mult.numel())
    return ngram_hash.reference(window, mult, vocab, offsets, eos, 1).reshape(-1)


def test_guard_refuses_short_query_start_loc() -> None:
    args = _build(dict(lengths=(1, 1, 1)), seed=3)
    args[4] = args[4][:-1]
    with validating(op), pytest.raises(AssertionError):
        op(*args)


@pytest.mark.parametrize(
    "lengths, pool_slots, ckpt",
    [
        ((1,) * 16, ENGINE_SLOTS, None),
        ((1,) * 128, TEP4_SLOTS, None),
        ((8,) * 128, TEP4_SLOTS, None),
        ((1,) * 64, QWEN4_35B_A3B_BF16_SLOTS, "qwen4_35b_a3b_bf16"),
        ((4,) * 64, QWEN4_35B_A3B_BF16_SLOTS, "qwen4_35b_a3b_bf16"),
    ],
    ids=["16x1-461", "128x1-1874", "128x8-1874", "64x1-69-bf16-host", "64x4-69-bf16-host"],
)
def test_cuda_graph_capture_and_replay(lengths, pool_slots, ckpt) -> None:
    """The note's replay cells: a replay reads the ids and pool written since capture."""
    spec = dict(lengths=lengths, pool_slots=pool_slots, eos_density=0.1)
    if ckpt is not None:
        spec.update(ckpt=ckpt, table="host")
    args = _build(spec, seed=11)
    warmup = torch.cuda.Stream()
    warmup.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warmup):
        op(*args)
    torch.cuda.current_stream().wait_stream(warmup)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_out = op(*args)
    fresh = _build(spec, seed=12)
    args[0].copy_(fresh[0])
    pool_before = args[1].clone()
    want, want_pool = op.reference(*args)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(graph_out, want)
    assert torch.equal(args[1], want_pool)
    assert not torch.equal(args[1], pool_before)


def test_per_sequence_rows_compile_at_first_call() -> None:
    """1 to 4 rows a sequence match the reference, and every `BLOCK_P` variant compiles at the
    first call per carry flag: later row counts add no compiled variant."""
    kernel = _embed_module._ple_ngram_embed_kernel
    dev = torch.cuda.current_device()
    seen = {}
    for carries in (None, [True, False, True, True]):
        for rows in (1, 2, 3, 4):
            spec = dict(lengths=(rows,) * 4, pool_slots=8, carries=carries, eos_density=0.1)
            args = _build(spec, seed=20 + rows)
            ref, ref_pool = op.reference(*args)
            out = op(*args)
            torch.cuda.synchronize()
            assert torch.equal(out, ref) and torch.equal(args[1], ref_pool), (rows, carries)
            seen[(carries is None, rows)] = len(kernel.device_caches[dev][0])
    for flag in (True, False):
        counts = {seen[(flag, rows)] for rows in (1, 2, 3, 4)}
        assert len(counts) == 1, f"carry={not flag}: variants per row count {seen}"


@pytest.mark.parametrize("world", (2, 4))
@pytest.mark.parametrize("lengths", ((3, 1, 4), (300, 7)), ids=("per-sequence", "rows"))
def test_row_windows_sum_to_the_whole_table(world, lengths) -> None:
    """Each rank's `row_window` share matches the reference, from a slice of the table (its own
    rows, `base = lo`) or from the whole table (`base = 0`); the shares sum to the whole output."""
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp import ple_host_table

    args = _build(dict(lengths=lengths, pool_slots=8), seed=31 + world)
    table = args[5]
    rows, cols = table.shape
    whole = op(*([a.clone() if isinstance(a, torch.Tensor) else a for a in args]))
    total = torch.zeros_like(whole, dtype=torch.float32)
    for rank in range(world):
        lo, hi = ple_host_table.owned_rows(rank, world, rows, cols, align=cols)
        for view, base in ((table[lo:hi], lo), (table, 0)):
            # Fresh arguments for each call: the op advances the context pool in place.
            call, ref_call = (
                [a.clone() if isinstance(a, torch.Tensor) else a for a in args] for _ in range(2)
            )
            call[5] = ref_call[5] = view
            share = op(*call, row_window=(lo, hi, base))
            ref, _ = op.reference(*ref_call, row_window=(lo, hi, base))
            assert torch.equal(share, ref), (rank, base)
        total += share.float()
    assert torch.equal(total.to(whole.dtype), whole)
