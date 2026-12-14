# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The native trtllm.engine.v1 wire codec against the pure-Python one.

Both backends get the same inputs: encoders must produce identical bytes, decoders
identical rows, and malformed input must be rejected by both.
"""

from __future__ import annotations

import math
import random
import struct
from types import ModuleType
from typing import Callable, TypeVar

import pytest
from google.protobuf.descriptor import FieldDescriptor
from google.protobuf.message import Message as ProtoMessage

from tensorrt_llm.contracts.engine.v1 import _native
from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import wire_codec as wc

__extra_import_path__ = ["."]
from _zmq_wire_test_helpers import require_step_result  # noqa: E402

pytestmark = pytest.mark.cpu_only

_MsgT = TypeVar("_MsgT", bound=ProtoMessage)


def _require_native() -> ModuleType:
    native = _native.native_module()
    if native is not None:
        return native
    try:
        import tensorrt_llm.bindings  # noqa: F401
    except ImportError:
        pytest.skip("neither the bindings module nor engine_wire_standalone imports")
    pytest.fail("tensorrt_llm.bindings imports but has no internal.engine_wire")


@pytest.fixture(scope="module")
def native() -> ModuleType:
    return _require_native()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_NAN_KEY = "nan"


def _norm_float(v: float | None) -> str | bytes | None:
    if v is None:
        return None
    return _NAN_KEY if math.isnan(v) else struct.pack("<d", v)


def _row_key(row: wc.FrameRow) -> tuple[object, ...]:
    extra = row.extra
    assert extra is None or isinstance(extra, pb.output_pb2.RowExtra)
    return (
        row.handle,
        list(row.tokens),
        row.finish,
        row.row_flags,
        row.seq,
        row.stop_index,
        row.replace_from,
        _norm_float(row.cum_logprob),
        row.decoding_iter,
        row.cached_tokens,
        None if row.lp_sampled is None else [_norm_float(v) for v in row.lp_sampled],
        None if row.lp_rank is None else list(row.lp_rank),
        None
        if row.lp_topk is None
        else [[(cid, _norm_float(lp)) for cid, lp in cands] for cands in row.lp_topk],
        None if extra is None else extra.SerializeToString(),
        _norm_float(row.avg_decoded_tokens_per_iter),
    )


def _frame_key(decoded: wc.DecodedFrame) -> tuple[object, ...]:
    return (
        decoded.frame_seq,
        decoded.iter_first,
        decoded.iter_last,
        decoded.emit_time_ns,
        [_row_key(r) for r in decoded.rows],
        [m.SerializeToString() for m in decoded.acks],
        [m.SerializeToString() for m in decoded.iteration_stats],
        [m.SerializeToString() for m in decoded.lora_set_changed],
    )


def _f32(rng: random.Random) -> float:
    return struct.unpack("<f", struct.pack("<f", rng.uniform(-30.0, 0.0)))[0]


def _is_repeated(field: FieldDescriptor) -> bool:
    is_repeated = getattr(field, "is_repeated", None)
    if is_repeated is not None:
        return bool(is_repeated)
    return field.is_repeated


def _random_message(message: _MsgT, rng: random.Random, depth: int = 0) -> _MsgT:
    """Fill a protobuf message with random values for every kind of field it has."""
    for field in message.DESCRIPTOR.fields:
        if rng.random() < 0.4:
            continue
        if field.type == FieldDescriptor.TYPE_MESSAGE:
            if field.message_type.GetOptions().map_entry or depth >= 2:
                continue
            if _is_repeated(field):
                for _ in range(rng.randint(0, 2)):
                    _random_message(getattr(message, field.name).add(), rng, depth + 1)
            else:
                _random_message(getattr(message, field.name), rng, depth + 1)
                getattr(message, field.name).SetInParent()
            continue
        values = [_random_scalar(field, rng) for _ in range(rng.randint(0, 3))]
        if _is_repeated(field):
            getattr(message, field.name).extend(values)
        elif values:
            setattr(message, field.name, values[0])
    return message


def _random_scalar(field: FieldDescriptor, rng: random.Random) -> int | float | bool | str | bytes:
    t = field.type
    if t == FieldDescriptor.TYPE_ENUM:
        return rng.choice(field.enum_type.values).number
    if t == FieldDescriptor.TYPE_BOOL:
        return rng.random() < 0.5
    if t == FieldDescriptor.TYPE_STRING:
        return rng.choice(["", "a", "λ-text", "x" * 40])
    if t == FieldDescriptor.TYPE_BYTES:
        return bytes(rng.randrange(256) for _ in range(rng.randint(0, 12)))
    if t in (FieldDescriptor.TYPE_FLOAT,):
        return _f32(rng)
    if t in (FieldDescriptor.TYPE_DOUBLE,):
        return rng.uniform(-1e6, 1e6)
    if t in (
        FieldDescriptor.TYPE_UINT32,
        FieldDescriptor.TYPE_FIXED32,
    ):
        return rng.choice([0, 1, rng.randrange(2**32)])
    if t in (FieldDescriptor.TYPE_UINT64, FieldDescriptor.TYPE_FIXED64):
        return rng.choice([0, 1, rng.randrange(2**64)])
    if t in (
        FieldDescriptor.TYPE_INT32,
        FieldDescriptor.TYPE_SINT32,
        FieldDescriptor.TYPE_SFIXED32,
    ):
        return rng.randrange(-(2**31), 2**31)
    return rng.randrange(-(2**63), 2**63)


def _random_rows(rng: random.Random, n: int) -> list[wc.FrameRow]:
    use_lp = rng.random() < 0.6
    use_topk = rng.random() < 0.5
    rows = []
    for _ in range(n):
        nt = rng.choice([0, 1, 1, 2, 4, 7])
        tokens = [
            rng.randrange(-(2**31), 2**31) if rng.random() < 0.05 else rng.randrange(200000)
            for _ in range(nt)
        ]
        lp_sampled = None
        lp_rank = None
        lp_topk = None
        if use_lp and rng.random() < 0.7:
            lp_sampled = [float("nan") if rng.random() < 0.1 else _f32(rng) for _ in range(nt)]
            if rng.random() < 0.7:
                lp_rank = [rng.randrange(1, 50) for _ in range(nt)]
        if use_topk and rng.random() < 0.7:
            lp_topk = [
                [(rng.randrange(200000), _f32(rng)) for _ in range(rng.choice([0, 1, 5]))]
                for _ in range(nt)
            ]
        extra = None
        if rng.random() < 0.2:
            extra = _random_message(pb.output_pb2.RowExtra(), rng)
        rows.append(
            wc.FrameRow(
                handle=rng.choice([0, 1, rng.randrange(2**64), 2**64 - 1]),
                tokens=tokens,
                finish=rng.randrange(256) if rng.random() < 0.3 else 0,
                row_flags=rng.randrange(16),
                seq=rng.choice([0, 0, 1, 2**32 - 1]),
                stop_index=rng.choice([wc.NO_STOP_INDEX, wc.NO_STOP_INDEX, 0, 3, -(2**31)]),
                replace_from=rng.choice([wc.NO_REPLACE_FROM, wc.NO_REPLACE_FROM, 0, 5]),
                cum_logprob=rng.choice([None, None, -1.25, float("nan"), rng.uniform(-100, 0)]),
                decoding_iter=rng.choice([0, 0, 1, 2**32 - 1]),
                cached_tokens=rng.choice([0, 0, 16]),
                lp_sampled=lp_sampled,
                lp_rank=lp_rank,
                lp_topk=lp_topk,
                extra=extra,
                avg_decoded_tokens_per_iter=rng.choice(
                    [None, None, 0.0, 1.0, float("nan"), _f32(rng)]
                ),
            )
        )
    return rows


def _random_header(rng: random.Random) -> dict:
    return dict(
        frame_seq=rng.randrange(1, 2**40),
        iter_first=rng.choice([0, 7]),
        iter_last=rng.choice([0, 9]),
        emit_time_ns=rng.choice([0, rng.randrange(2**63)]),
        acks=[
            _random_message(pb.common_pb2.SubmitAck(), rng) for _ in range(rng.choice([0, 0, 2]))
        ],
        iteration_stats=[
            _random_message(pb.stats_pb2.IterationStats(), rng) for _ in range(rng.choice([0, 1]))
        ],
        lora_set_changed=[
            _random_message(pb.common_pb2.LoraSetChanged(), rng) for _ in range(rng.choice([0, 1]))
        ],
    )


def _decode_both(data: bytes) -> list[tuple[str, object]]:
    """(python_result, cpp_result); each is ("ok", key) or ("error", exception type)."""
    out: list[tuple[str, object]] = []
    for backend in ("python", "cpp"):
        try:
            out.append(("ok", _frame_key(wc.decode_frame_bytes(data, backend=backend))))
        except ValueError as exc:
            out.append(("error", type(exc)))
    return out


# ---------------------------------------------------------------------------
# Frame encode / decode equivalence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(40))
def test_random_frames_encode_identically_and_decode_equal(native: ModuleType, seed: int) -> None:
    rng = random.Random(seed)
    n = rng.choice([0, 1, 2, 3, 8, 33, 128])
    rows = _random_rows(rng, n)
    header = _random_header(rng)
    for server_message in (False, True):
        py = wc.encode_frame_bytes(rows, server_message=server_message, backend="python", **header)
        cpp = wc.encode_frame_bytes(rows, server_message=server_message, backend="cpp", **header)
        assert py == cpp
    data = wc.encode_frame_bytes(rows, backend="python", **header)
    py_decoded, cpp_decoded = _decode_both(data)
    assert py_decoded[0] == "ok"
    assert py_decoded == cpp_decoded

    py_frame = wc.encode_frame(rows, backend="python", **header)
    cpp_frame = wc.encode_frame(rows, backend="cpp", **header)
    assert py_frame == cpp_frame
    assert [_row_key(r) for r in wc.decode_frame(py_frame, backend="python")] == [
        _row_key(r) for r in wc.decode_frame(py_frame, backend="cpp")
    ]

    kind_py, payload_py = wc.parse_server_message(
        wc.encode_frame_bytes(rows, server_message=True, backend="python", **header),
        backend="python",
    )
    kind_cpp, payload_cpp = wc.parse_server_message(
        wc.encode_frame_bytes(rows, server_message=True, backend="cpp", **header), backend="cpp"
    )
    assert kind_py == kind_cpp == "frame"
    assert _frame_key(payload_py) == _frame_key(payload_cpp)


def test_edge_rows(native: ModuleType) -> None:
    rows = [
        # HAS_EXTRA set without an extra is cleared; other flags are kept.
        wc.FrameRow(
            handle=2**64 - 1, tokens=[], row_flags=wc.ROW_FLAG_HAS_EXTRA | wc.ROW_FLAG_SEQ_FINAL
        ),
        # An explicit NaN cum_logprob sets ROW_FLAG_HAS_CUM_LOGPROB and decodes as NaN.
        wc.FrameRow(
            handle=1, tokens=[1, 2], cum_logprob=float("nan"), lp_sampled=[float("nan")] * 2
        ),
        # Logprob lists on an empty row.
        wc.FrameRow(handle=2, tokens=[], lp_sampled=[], lp_rank=[], lp_topk=[]),
        wc.FrameRow(
            handle=3,
            tokens=[-(2**31), 2**31 - 1],
            seq=2**32 - 1,
            stop_index=-(2**31),
            replace_from=0xFFFFFFFE,
            decoding_iter=2**32 - 1,
            cached_tokens=2**32 - 1,
            finish=255,
            row_flags=0xFFFF & ~wc.ROW_FLAG_HAS_EXTRA,
            lp_topk=[[], [(7, -0.5)]],
            extra=pb.output_pb2.RowExtra(),
        ),
    ]
    header = dict(frame_seq=1, acks=[pb.common_pb2.SubmitAck()])
    py = wc.encode_frame_bytes(rows, backend="python", **header)
    assert py == wc.encode_frame_bytes(rows, backend="cpp", **header)
    py_decoded, cpp_decoded = _decode_both(py)
    assert py_decoded[0] == "ok" and py_decoded == cpp_decoded
    for backend in ("python", "cpp"):
        decoded = wc.decode_frame_bytes(py, backend=backend)
        assert decoded.rows[0].row_flags == wc.ROW_FLAG_SEQ_FINAL
        assert (decoded.rows[0].row_flags & wc.ROW_FLAG_HAS_EXTRA) == 0
        assert decoded.rows[1].cum_logprob is not None and math.isnan(decoded.rows[1].cum_logprob)
        assert (decoded.rows[1].row_flags & wc.ROW_FLAG_HAS_CUM_LOGPROB) != 0
        assert (decoded.rows[3].row_flags & wc.ROW_FLAG_HAS_CUM_LOGPROB) == 0
        assert decoded.rows[3].cum_logprob is None

    # Only logprob lists with no tokens: no logprob column is written.
    rows = [wc.FrameRow(handle=1, tokens=[], lp_sampled=[], lp_topk=[])]
    assert wc.encode_frame_bytes(rows, frame_seq=1, backend="python") == wc.encode_frame_bytes(
        rows, frame_seq=1, backend="cpp"
    )
    # An empty frame carries only its header and piggybacked messages.
    empty = wc.encode_frame_bytes(
        [], frame_seq=5, iter_first=3, backend="cpp", acks=[pb.common_pb2.SubmitAck()]
    )
    assert empty == wc.encode_frame_bytes(
        [], frame_seq=5, iter_first=3, backend="python", acks=[pb.common_pb2.SubmitAck()]
    )
    assert wc.decode_frame_bytes(empty, backend="cpp").rows == []


def test_native_accepts_serialized_messages(native: ModuleType) -> None:
    extra = pb.output_pb2.RowExtra(error=pb.common_pb2.ErrorInfo(message="boom"))
    ack = pb.common_pb2.SubmitAck(batch_seq=4)
    stats = pb.stats_pb2.IterationStats(iter=7)
    lora = pb.common_pb2.LoraSetChanged(removed=[42])
    rows = [wc.FrameRow(handle=1, tokens=[3], extra=extra)]
    expected = wc.encode_frame_bytes(
        rows,
        frame_seq=1,
        acks=[ack],
        iteration_stats=[stats],
        lora_set_changed=[lora],
        backend="python",
    )
    assert (
        native.encode_frame(
            rows,
            frame_seq=1,
            acks=[ack],
            iteration_stats=[stats],
            lora_set_changed=[lora],
        )
        == expected
    )

    for wrap in (bytes, bytearray, memoryview):
        rows_bytes = [wc.FrameRow(handle=1, tokens=[3], extra=wrap(extra.SerializeToString()))]
        acks_bytes = [wrap(ack.SerializeToString())]
        stats_bytes = [wrap(stats.SerializeToString())]
        lora_bytes = [wrap(lora.SerializeToString())]
        py_encoded = wc.encode_frame_bytes(
            rows_bytes,
            frame_seq=1,
            acks=acks_bytes,
            iteration_stats=stats_bytes,
            lora_set_changed=lora_bytes,
            backend="python",
        )
        cpp_encoded = wc.encode_frame_bytes(
            rows_bytes,
            frame_seq=1,
            acks=acks_bytes,
            iteration_stats=stats_bytes,
            lora_set_changed=lora_bytes,
            backend="cpp",
        )
        assert py_encoded == expected
        assert cpp_encoded == expected
        assert wc.encode_frame(
            rows_bytes,
            frame_seq=1,
            acks=acks_bytes,
            iteration_stats=stats_bytes,
            lora_set_changed=lora_bytes,
            backend="python",
        ) == wc.encode_frame(
            rows_bytes,
            frame_seq=1,
            acks=acks_bytes,
            iteration_stats=stats_bytes,
            lora_set_changed=lora_bytes,
            backend="cpp",
        )

    for backend in ("python", "cpp"):
        with pytest.raises(ValueError):
            wc.encode_frame_bytes(
                [wc.FrameRow(handle=1, tokens=[3], extra=b"\xff\xff")],
                frame_seq=1,
                backend=backend,
            )
        with pytest.raises(ValueError):
            wc.encode_frame_bytes([], frame_seq=1, acks=[b"\xff\xff"], backend=backend)
        with pytest.raises(ValueError):
            wc.encode_frame_bytes([], frame_seq=1, iteration_stats=[b"\xff\xff"], backend=backend)
        with pytest.raises(ValueError):
            wc.encode_frame_bytes([], frame_seq=1, lora_set_changed=[b"\xff\xff"], backend=backend)


@pytest.mark.parametrize(
    "row, error",
    [
        (wc.FrameRow(handle=-1, tokens=[]), OverflowError),
        (wc.FrameRow(handle=2**64, tokens=[]), OverflowError),
        (wc.FrameRow(handle=1, tokens=[2**31]), OverflowError),
        (wc.FrameRow(handle=1, tokens=[1.5]), TypeError),
        (wc.FrameRow(handle=1, tokens=[], seq=-1), OverflowError),
        (wc.FrameRow(handle=1, tokens=[], finish=256), OverflowError),
        (wc.FrameRow(handle=1, tokens=[], row_flags=1 << 16), OverflowError),
        (wc.FrameRow(handle=1, tokens=[1], lp_sampled=[0.0, 0.0]), ValueError),
        (wc.FrameRow(handle=1, tokens=[1], lp_rank=[]), ValueError),
        (wc.FrameRow(handle=1, tokens=[1], lp_topk=[[(1, 0.0)], []]), ValueError),
        (wc.FrameRow(handle=1, tokens=[1], lp_topk=[[(1, 0.0, 2)]]), ValueError),
        (wc.FrameRow(handle=1, tokens=[], extra=pb.common_pb2.SubmitAck()), TypeError),
    ],
)
def test_invalid_rows_raise_on_both(
    native: ModuleType, row: wc.FrameRow, error: type[Exception]
) -> None:
    for backend in ("python", "cpp"):
        with pytest.raises(error):
            wc.encode_frame_bytes([row], frame_seq=1, backend=backend)


def _corrupt_frames() -> dict[str, bytes]:
    rows = [
        wc.FrameRow(
            handle=1, tokens=[1, 2], lp_sampled=[-0.1, -0.2], lp_topk=[[(1, -0.1)], [(2, -0.2)]]
        ),
        wc.FrameRow(handle=2, tokens=[3], extra=pb.output_pb2.RowExtra()),
    ]
    base = wc.encode_frame(rows, frame_seq=1, backend="python")

    def mutate(fn: Callable[[ProtoMessage], object]) -> bytes:
        frame = pb.output_pb2.Frame()
        frame.CopyFrom(base)
        fn(frame)
        return frame.SerializeToString()

    def u32(*values: int) -> bytes:
        return struct.pack(f"<{len(values)}I", *values)

    cases = {
        "handle_short": lambda f: setattr(f, "handle", f.handle[:-1]),
        "seq_wrong_len": lambda f: setattr(f, "seq", u32(1)),
        "offsets_missing": lambda f: setattr(f, "token_offsets", b""),
        "offsets_first_nonzero": lambda f: setattr(f, "token_offsets", u32(1, 2, 3)),
        "offsets_not_monotonic": lambda f: setattr(f, "token_offsets", u32(0, 3, 2)),
        "tokens_short": lambda f: setattr(f, "tokens", f.tokens[:-1]),
        "tokens_without_offsets": lambda f: (
            setattr(f, "token_offsets", u32(0, 0, 0)),
            setattr(f, "lp_sampled", b""),
            setattr(f, "lp_topk_offsets", b""),
        ),
        "finish_missing": lambda f: setattr(f, "finish", b""),
        "row_flags_odd": lambda f: setattr(f, "row_flags", b"\x00"),
        "stop_index_short": lambda f: setattr(f, "stop_index", b"\x00\x00"),
        "cum_logprob_short": lambda f: setattr(f, "cum_logprob", b"\x00" * 8),
        "has_cum_logprob_missing_col": lambda f: (
            setattr(f, "row_flags", struct.pack("<2H", wc.ROW_FLAG_HAS_CUM_LOGPROB, 0)),
            f.ClearField("cum_logprob"),
        ),
        "extra_index_absent": lambda f: f.ClearField("extra_index"),
        "extra_index_out_of_range": lambda f: setattr(f, "extra_index", u32(wc.NO_EXTRA_INDEX, 5)),
        "lp_sampled_short": lambda f: setattr(f, "lp_sampled", f.lp_sampled[:-4]),
        "lp_rank_short": lambda f: setattr(f, "lp_rank", u32(1)),
        "lp_topk_offsets_first_nonzero": lambda f: setattr(f, "lp_topk_offsets", u32(1, 1, 2, 2)),
        "lp_topk_offsets_not_monotonic": lambda f: setattr(f, "lp_topk_offsets", u32(0, 2, 1, 2)),
        "lp_topk_ids_short": lambda f: setattr(f, "lp_topk_ids", f.lp_topk_ids[:-4]),
        "lp_topk_logprobs_long": lambda f: setattr(
            f, "lp_topk_logprobs", f.lp_topk_logprobs + b"\x00" * 4
        ),
        "huge_n_rows": lambda f: setattr(f, "n_rows", 2**32 - 1),
    }
    out = {name: mutate(fn) for name, fn in cases.items()}
    raw = base.SerializeToString()
    out["garbage"] = b"\xff\xff\xff\xff"
    out["truncated_varint"] = raw[:1] + b"\x80"
    for cut in (1, 3, len(raw) // 2, len(raw) - 1):
        out[f"truncated_{cut}"] = raw[:cut]
    return out


@pytest.mark.parametrize("name, data", sorted(_corrupt_frames().items()))
def test_malformed_frames_rejected_by_both(native: ModuleType, name: str, data: bytes) -> None:
    py_result, cpp_result = _decode_both(data)
    assert py_result == cpp_result, name
    if not name.startswith("truncated_"):
        assert py_result[0] == "error", name


def test_lp_topk_zero_candidates_validation(native: ModuleType) -> None:
    """[0, 0] lp_topk_offsets accepts empty candidate columns and rejects trailing bytes."""
    row = wc.FrameRow(handle=1, tokens=[7], lp_sampled=[-0.5], lp_topk=[[]])
    valid_frame = wc.encode_frame([row], frame_seq=1, backend="python")
    assert valid_frame.lp_topk_offsets == struct.pack("<2I", 0, 0)
    assert valid_frame.lp_topk_ids == b""
    assert valid_frame.lp_topk_logprobs == b""

    valid_raw = valid_frame.SerializeToString()
    assert valid_raw == wc.encode_frame_bytes([row], frame_seq=1, backend="cpp")
    py_ok, cpp_ok = _decode_both(valid_raw)
    assert py_ok[0] == "ok" and py_ok == cpp_ok
    for backend in ("python", "cpp"):
        decoded = wc.decode_frame_bytes(valid_raw, backend=backend)
        assert decoded.rows[0].lp_topk == [[]]

    for bad_ids, bad_lps in (
        (struct.pack("<i", 42), b""),
        (b"", struct.pack("<f", -0.5)),
        (struct.pack("<i", 42), struct.pack("<f", -0.5)),
    ):
        bad_frame = pb.output_pb2.Frame()
        bad_frame.CopyFrom(valid_frame)
        bad_frame.lp_topk_ids = bad_ids
        bad_frame.lp_topk_logprobs = bad_lps
        bad_raw = bad_frame.SerializeToString()
        py_res, cpp_res = _decode_both(bad_raw)
        assert py_res == ("error", ValueError)
        assert cpp_res == ("error", ValueError)


def test_random_truncations_and_bitflips_agree(native: ModuleType) -> None:
    rng = random.Random(1234)
    rows = _random_rows(rng, 16)
    data = wc.encode_frame_bytes(rows, frame_seq=3, backend="python")
    for _ in range(300):
        mutated = bytearray(data)
        if rng.random() < 0.5:
            mutated = mutated[: rng.randrange(len(mutated))]
        else:
            pos = rng.randrange(len(mutated))
            mutated[pos] ^= 1 << rng.randrange(8)
        py_result, cpp_result = _decode_both(bytes(mutated))
        assert py_result[0] == cpp_result[0]
        if py_result[0] == "ok":
            assert py_result == cpp_result


# ---------------------------------------------------------------------------
# ClientMessage / ServerMessage envelopes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(10))
def test_submit_batch_roundtrip(native: ModuleType, seed: int) -> None:
    rng = random.Random(seed)
    requests = [
        _random_message(pb.request_pb2.Request(), rng) for _ in range(rng.choice([0, 1, 4, 16]))
    ]
    seq = rng.choice([0, 1, 2**64 - 1])
    py = wc.encode_submit_batch(requests, consumed_frame_seq=seq, backend="python")
    cpp = wc.encode_submit_batch(requests, consumed_frame_seq=seq, backend="cpp")
    assert py == cpp
    assert (
        native.encode_submit_batch(
            [r.SerializeToString() for r in requests], consumed_frame_seq=seq
        )
        == py
    )
    views = [wc.parse_client_message(py, backend=b) for b in ("python", "cpp")]
    assert views[0] == views[1]
    assert views[0].kind == "submit_batch" and views[0].requests == requests


def test_submit_batch_mixed_messages_and_bytes(native: ModuleType) -> None:
    req0 = pb.request_pb2.Request(handle=10, prompt_tokens=[1, 2])
    req1 = pb.request_pb2.Request(handle=20, prompt_tokens=[3])
    req2 = pb.request_pb2.Request(handle=30, prompt_tokens=[4, 5, 6])
    req3 = pb.request_pb2.Request(handle=40, prompt_tokens=[7])
    mixed: list[ProtoMessage | bytes | bytearray | memoryview] = [
        req0,
        req1.SerializeToString(),
        bytearray(req2.SerializeToString()),
        memoryview(req3.SerializeToString()),
    ]
    py = wc.encode_submit_batch(mixed, consumed_frame_seq=99, backend="python")
    cpp = wc.encode_submit_batch(mixed, consumed_frame_seq=99, backend="cpp")
    assert py == cpp

    expected = [req0, req1, req2, req3]
    expected_handles = [10, 20, 30, 40]
    for backend in ("python", "cpp"):
        view = wc.parse_client_message(py, backend=backend)
        assert view.kind == "submit_batch"
        assert view.consumed_frame_seq == 99
        assert view.requests == expected
        assert [r.handle for r in view.requests] == expected_handles

    for bad in (b"\xff\xff", bytearray(b"\xff\xff"), memoryview(b"\xff\xff")):
        for backend in ("python", "cpp"):
            with pytest.raises(ValueError):
                wc.encode_submit_batch([req0, bad], consumed_frame_seq=1, backend=backend)


def test_client_message_kinds(native: ModuleType) -> None:
    cancels = [(1, 1), (2**64 - 1, 2)]
    messages = [
        wc.encode_cancel_batch(
            cancels, cancel_all=True, cancel_all_reason=3, consumed_frame_seq=9, backend="python"
        ),
        wc.encode_cancel_batch([], backend="python"),
        pb.session_pb2.ClientMessage(
            progress=pb.session_pb2.Progress(consumed_frame_seq=4)
        ).SerializeToString(),
        pb.session_pb2.ClientMessage(
            open=pb.session_pb2.SessionOpen(frontend_label="fe")
        ).SerializeToString(),
        b"",
    ]
    assert messages[0] == wc.encode_cancel_batch(
        cancels, cancel_all=True, cancel_all_reason=3, consumed_frame_seq=9, backend="cpp"
    )
    for data in messages:
        assert wc.parse_client_message(data, backend="python") == wc.parse_client_message(
            data, backend="cpp"
        )
    view = wc.parse_client_message(messages[0], backend="cpp")
    assert view.kind == "cancel_batch" and view.cancels == cancels and view.cancel_all


@pytest.mark.parametrize("data", [b"\xff", b"\x12\x05\x0a", b"\x12\x02\x0a\x05"])
def test_malformed_client_message_rejected_by_both(native: ModuleType, data: bytes) -> None:
    for backend in ("python", "cpp"):
        with pytest.raises(ValueError):
            wc.parse_client_message(data, backend=backend)


def test_server_message_kinds(native: ModuleType) -> None:
    rng = random.Random(7)
    messages = [
        pb.session_pb2.ServerMessage(submit_ack=_random_message(pb.common_pb2.SubmitAck(), rng)),
        pb.session_pb2.ServerMessage(notice=pb.session_pb2.SessionNotice(message="draining")),
        pb.session_pb2.ServerMessage(
            iteration_stats=_random_message(pb.stats_pb2.IterationStats(), rng)
        ),
        pb.session_pb2.ServerMessage(lora_set_changed=pb.common_pb2.LoraSetChanged()),
        pb.session_pb2.ServerMessage(accepted=pb.session_pb2.SessionAccepted(session_id=3)),
        pb.session_pb2.ServerMessage(),
    ]
    for message in messages:
        data = message.SerializeToString()
        assert wc.parse_server_message(data, backend="python") == wc.parse_server_message(
            data, backend="cpp"
        )
    for backend in ("python", "cpp"):
        with pytest.raises(ValueError):
            wc.parse_server_message(b"\x12\x05\x0a", backend=backend)


# ---------------------------------------------------------------------------
# Backend selection
# ---------------------------------------------------------------------------


def test_backend_selection(monkeypatch: pytest.MonkeyPatch, native: ModuleType) -> None:
    assert _native.resolve("python") is None
    assert _native.resolve("cpp") is native
    assert _native.resolve("auto") is native
    assert _native.resolve() is native
    assert _native.resolve(auto_native=False) is None
    assert _native.resolve("cpp", auto_native=False) is native
    with pytest.raises(ValueError, match="backend="):
        _native.resolve("rust")
    monkeypatch.setattr(_native, "_native_module", None)
    assert _native.resolve("auto") is None
    with pytest.raises(ImportError):
        _native.resolve("cpp")


def test_writable_buffer_inputs_decoded_safely(native: ModuleType) -> None:
    """Stable writable buffer exporters (bytearray, memoryview) decode with Python/C++ parity."""
    rng = random.Random(99)
    rows = _random_rows(rng, 4)
    raw_frame = wc.encode_frame_bytes(rows, frame_seq=11, backend="python")
    ba_frame = bytearray(raw_frame)
    mv_frame = memoryview(ba_frame)
    assert _frame_key(wc.decode_frame_bytes(ba_frame, backend="cpp")) == _frame_key(
        wc.decode_frame_bytes(raw_frame, backend="python")
    )
    assert _frame_key(wc.decode_frame_bytes(mv_frame, backend="cpp")) == _frame_key(
        wc.decode_frame_bytes(raw_frame, backend="python")
    )

    raw_smsg = pb.session_pb2.ServerMessage(
        notice=pb.session_pb2.SessionNotice(message="buf")
    ).SerializeToString()
    assert wc.parse_server_message(bytearray(raw_smsg), backend="cpp") == wc.parse_server_message(
        raw_smsg, backend="python"
    )

    raw_cmsg = wc.encode_cancel_batch([(1, 1)], backend="python")
    assert wc.parse_client_message(bytearray(raw_cmsg), backend="cpp") == wc.parse_client_message(
        raw_cmsg, backend="python"
    )


def _pack_cpp_result_bytes(
    *,
    is_final: bool = False,
    output_token_ids: list[list[int]] = ([10, 11],),
    finish_reasons: list[int] = (0,),
    has_ctx: bool = False,
    decoding_iter: int = 3,
    avg_decoded: float = 1.0,
    sequence_index: int = 0,
    is_sequence_final: bool = False,
    has_perf: bool = False,
) -> bytes:
    """Serialize a C++ tensorrt_llm::executor::Result matching Serialization::serialize(Result)."""
    parts: list[bytes] = [struct.pack("<?Q", is_final, len(output_token_ids))]
    for beam in output_token_ids:
        parts.append(struct.pack("<Q", len(beam)))
        if beam:
            parts.append(struct.pack(f"<{len(beam)}i", *beam))
    parts.append(struct.pack("<Q", len(finish_reasons)))
    if finish_reasons:
        parts.append(struct.pack(f"<{len(finish_reasons)}i", *finish_reasons))
    parts.append(struct.pack("<?", has_ctx))
    parts.append(
        struct.pack(
            "<ifi??",
            decoding_iter,
            avg_decoded,
            sequence_index,
            is_sequence_final,
            has_perf,
        )
    )
    return b"".join(parts)


def test_step_fast_path_encode_decode_parity(native: ModuleType) -> None:
    """Native encode_step_fast and decode_step_server_message_fast match Python byte-for-byte."""
    import types

    from tensorrt_llm.executor.zmq_wire.codec import (
        ZmqFinishReason,
        ZmqLogprob,
        ZmqStepResponse,
        ZmqStepResult,
        decode_step_server_message_bytes,
        encode_step_responses_bytes,
    )

    # 1. Plain ZmqStepResponse batch (no logprobs, simple float logprobs, dict top-k logprobs, beam).
    rsps = [
        ZmqStepResponse(
            client_id=101,
            request_id=101,
            result=ZmqStepResult(
                is_final=False,
                is_request_done=False,
                sequence_index=0,
                output_token_ids=[[42, 43]],
                finish_reasons=[ZmqFinishReason.NOT_FINISHED],
                decoding_iter=5,
                cached_tokens=16,
            ),
        ),
        ZmqStepResponse(
            client_id=102,
            request_id=102,
            result=ZmqStepResult(
                is_final=False,
                is_request_done=False,
                sequence_index=1,
                output_token_ids=[[7]],
                cum_log_probs=[-0.5],
                log_probs=[[[-0.5][0]]],
                finish_reasons=[ZmqFinishReason.NOT_FINISHED],
                decoding_iter=2,
            ),
        ),
        ZmqStepResponse(
            client_id=103,
            request_id=103,
            result=ZmqStepResult(
                is_final=False,
                is_request_done=False,
                sequence_index=0,
                output_token_ids=[[50], [60]],
                cum_log_probs=[-1.0, -1.5],
                log_probs=[
                    [{50: ZmqLogprob(logprob=-0.4, rank=1), 51: ZmqLogprob(logprob=-0.8, rank=2)}],
                    [
                        {
                            61: ZmqLogprob(logprob=-0.3, rank=1),
                            62: ZmqLogprob(logprob=-0.7, rank=2),
                            60: ZmqLogprob(logprob=-2.1, rank=9),
                        }
                    ],
                ],
                finish_reasons=[ZmqFinishReason.NOT_FINISHED, ZmqFinishReason.NOT_FINISHED],
                replace_from=0,
                decoding_iter=4,
            ),
        ),
    ]

    py_bytes = encode_step_responses_bytes(
        rsps, frame_seq=7, iter_first=9, iter_last=9, emit_time_ns=123456, backend="python"
    )
    cpp_bytes = encode_step_responses_bytes(
        rsps, frame_seq=7, iter_first=9, iter_last=9, emit_time_ns=123456, backend="cpp"
    )
    assert cpp_bytes == py_bytes

    results_map = {
        103: types.SimpleNamespace(
            sampling_params=types.SimpleNamespace(
                use_beam_search=True, logprobs_simple_format=False
            )
        ),
    }
    fseq_cpp, dec_cpp, pre_fin = decode_step_server_message_bytes(
        cpp_bytes, results_map=results_map, backend="cpp"
    )
    assert pre_fin is True
    assert fseq_cpp == 7
    assert len(dec_cpp) == 3  # beam rows for client 103 coalesced into 1 response
    assert dec_cpp[0].client_id == 101
    assert require_step_result(dec_cpp[0]).output_token_ids == [[42, 43]]
    assert require_step_result(dec_cpp[0]).cached_tokens == 16
    assert require_step_result(dec_cpp[0]).decoding_iter == 5
    assert dec_cpp[0].result.context_phase_params is None
    assert dec_cpp[1].client_id == 102
    assert require_step_result(dec_cpp[1]).sequence_index == 1
    assert math.isclose(require_step_result(dec_cpp[1]).cum_log_probs[0], -0.5, rel_tol=1e-6)
    assert math.isclose(require_step_result(dec_cpp[1]).log_probs[0][0], -0.5, rel_tol=1e-6)
    assert dec_cpp[2].client_id == 103
    assert require_step_result(dec_cpp[2]).output_token_ids == [[50], [60]]
    assert require_step_result(dec_cpp[2]).log_probs[1][0][60].rank == 9
    assert math.isclose(
        require_step_result(dec_cpp[2]).log_probs[1][0][60].logprob, -2.1, rel_tol=1e-5
    )

    # simple_format collapses dict logprobs to flat floats inside C++ decoder.
    results_map_simple = {
        103: types.SimpleNamespace(
            sampling_params=types.SimpleNamespace(use_beam_search=True, logprobs_simple_format=True)
        ),
    }
    _, dec_simple, pre_fin_simple = decode_step_server_message_bytes(
        cpp_bytes, results_map=results_map_simple, backend="cpp"
    )
    assert pre_fin_simple is True
    assert math.isclose(require_step_result(dec_simple[2]).log_probs[0][0], -0.4, rel_tol=1e-5)
    assert math.isclose(require_step_result(dec_simple[2]).log_probs[1][0], -2.1, rel_tol=1e-5)

    # 2. Serialized C++ LlmResult._result bytes fast path matches Python encoder after deserialize.
    raw_res_bytes = _pack_cpp_result_bytes(
        output_token_ids=[[100, 101]],
        finish_reasons=[0],
        decoding_iter=6,
        sequence_index=2,
    )
    lp_storage = types.SimpleNamespace(
        log_probs=[
            [
                {100: ZmqLogprob(logprob=-0.2, rank=1)},
                {101: ZmqLogprob(logprob=-0.3, rank=1), 102: ZmqLogprob(logprob=-0.9, rank=2)},
            ]
        ],
        cum_log_probs=[-0.5],
    )
    py_res = types.SimpleNamespace(_log_probs=lp_storage)
    fake_llm_res = types.SimpleNamespace(
        _result=raw_res_bytes,
        _py_result=py_res,
        is_final=False,
        cached_tokens=8,
    )
    fake_llm_rsp = types.SimpleNamespace(
        client_id=201,
        request_id=201,
        result=fake_llm_res,
        error_msg=None,
        has_error=lambda: False,
    )
    cpp_from_raw = encode_step_responses_bytes(
        [fake_llm_rsp], frame_seq=12, iter_first=3, iter_last=3, emit_time_ns=999, backend="cpp"
    )
    equiv_rsp = ZmqStepResponse(
        client_id=201,
        request_id=201,
        result=ZmqStepResult(
            is_final=False,
            is_request_done=False,
            sequence_index=2,
            output_token_ids=[[100, 101]],
            cum_log_probs=[-0.5],
            log_probs=lp_storage.log_probs,
            finish_reasons=[ZmqFinishReason.NOT_FINISHED],
            decoding_iter=6,
            cached_tokens=8,
            avg_decoded_tokens_per_iter=1.0,
        ),
    )
    py_equiv = encode_step_responses_bytes(
        [equiv_rsp], frame_seq=12, iter_first=3, iter_last=3, emit_time_ns=999, backend="python"
    )
    fast_from_raw = native.encode_step_fast(
        [fake_llm_rsp],
        frame_seq=12,
        iter_first=3,
        iter_last=3,
        emit_time_ns=999,
        server_message=True,
    )
    assert fast_from_raw is not None
    assert fast_from_raw == py_equiv
    assert cpp_from_raw == py_equiv

    # 3. Any cold/final response causes encode_step_fast and decode_step_server_message_fast
    #    to cleanly return None and fall back to the full Python path.
    final_rsp = ZmqStepResponse(
        client_id=301,
        request_id=301,
        result=ZmqStepResult(
            is_final=True,
            is_request_done=True,
            output_token_ids=[[9]],
            finish_reasons=[ZmqFinishReason.END_ID],
        ),
    )
    assert (
        native.encode_step_fast([final_rsp], frame_seq=1, iter_first=1, iter_last=1, emit_time_ns=1)
        is None
    )
    final_bytes = encode_step_responses_bytes(
        [final_rsp], frame_seq=1, iter_first=1, iter_last=1, emit_time_ns=1, backend="cpp"
    )
    fseq_f, dec_f, pre_fin_f = decode_step_server_message_bytes(final_bytes, backend="cpp")
    assert fseq_f == 1 and pre_fin_f is False and len(dec_f) == 1
    assert (
        require_step_result(dec_f[0]).is_final is True
        and require_step_result(dec_f[0]).is_request_done is True
    )

    # 4. Any non-None _additional_*_outputs on PyResult (even empty {} or {"hidden": []}) or
    #    routed_experts MUST trigger fallback (return None) so Python preserves empty dicts,
    #    whereas both set to None keeps encode_step_fast active.
    none_add_py_res = types.SimpleNamespace(
        _log_probs=lp_storage,
        _additional_context_outputs=None,
        _additional_generation_outputs=None,
    )
    none_add_llm_res = types.SimpleNamespace(
        _result=raw_res_bytes,
        _py_result=none_add_py_res,
        is_final=False,
        cached_tokens=8,
        routed_experts=None,
    )
    none_add_rsp = types.SimpleNamespace(
        client_id=202,
        request_id=202,
        result=none_add_llm_res,
        error_msg=None,
        has_error=lambda: False,
    )
    assert (
        native.encode_step_fast(
            [none_add_rsp], frame_seq=13, iter_first=3, iter_last=3, emit_time_ns=999
        )
        is not None
    )

    for empty_ctx, empty_gen in (
        ({"hidden": []}, {"hidden": []}),
        ({}, None),
        (None, {}),
    ):
        empty_add_py_res = types.SimpleNamespace(
            _log_probs=lp_storage,
            _additional_context_outputs=empty_ctx,
            _additional_generation_outputs=empty_gen,
        )
        empty_add_llm_res = types.SimpleNamespace(
            _result=raw_res_bytes,
            _py_result=empty_add_py_res,
            is_final=False,
            cached_tokens=8,
            routed_experts=None,
        )
        empty_add_rsp = types.SimpleNamespace(
            client_id=202,
            request_id=202,
            result=empty_add_llm_res,
            error_msg=None,
            has_error=lambda: False,
        )
        assert (
            native.encode_step_fast(
                [empty_add_rsp], frame_seq=13, iter_first=3, iter_last=3, emit_time_ns=999
            )
            is None
        )

    non_empty_py_res = types.SimpleNamespace(
        _log_probs=lp_storage,
        _additional_context_outputs={},
        _additional_generation_outputs={"hidden": [1]},
    )
    non_empty_llm_res = types.SimpleNamespace(
        _result=raw_res_bytes,
        _py_result=non_empty_py_res,
        is_final=False,
        cached_tokens=8,
    )
    non_empty_rsp = types.SimpleNamespace(
        client_id=203,
        request_id=203,
        result=non_empty_llm_res,
        error_msg=None,
        has_error=lambda: False,
    )
    assert (
        native.encode_step_fast(
            [non_empty_rsp], frame_seq=14, iter_first=3, iter_last=3, emit_time_ns=999
        )
        is None
    )

    routed_llm_res = types.SimpleNamespace(
        _result=raw_res_bytes,
        _py_result=none_add_py_res,
        is_final=False,
        cached_tokens=8,
        routed_experts=[1, 2],
    )
    routed_rsp = types.SimpleNamespace(
        client_id=204,
        request_id=204,
        result=routed_llm_res,
        error_msg=None,
        has_error=lambda: False,
    )
    assert (
        native.encode_step_fast(
            [routed_rsp], frame_seq=15, iter_first=3, iter_last=3, emit_time_ns=999
        )
        is None
    )

    # 5. Slotted serialized LlmResult (no __dict__) with real non-final cold fields (row_flags /
    #    prompt_logprobs) bails cleanly, whereas slotted and dict non-final serialized results
    #    carrying spec-dec counters stay on encode_step_fast and match Python byte-for-byte.
    class _SlottedColdRes:
        __slots__ = (
            "_result",
            "_py_result",
            "is_final",
            "cached_tokens",
            "row_flags",
            "prompt_logprobs",
        )

        def __init__(
            self,
            raw: bytes,
            py_r: object,
            *,
            row_flags: int = 0,
            prompt_logprobs: object = None,
        ) -> None:
            self._result = raw
            self._py_result = py_r
            self.is_final = False
            self.cached_tokens = 8
            self.row_flags = row_flags
            self.prompt_logprobs = prompt_logprobs

    for cid, slotted_res in (
        (205, _SlottedColdRes(raw_res_bytes, py_res, row_flags=wc.ROW_FLAG_FIRST_ROW)),
        (
            208,
            _SlottedColdRes(
                raw_res_bytes,
                py_res,
                prompt_logprobs=pb.output_pb2.PromptLogprobs(start=0, count=0),
            ),
        ),
    ):
        slotted_rsp = types.SimpleNamespace(
            client_id=cid,
            request_id=cid,
            result=slotted_res,
            error_msg=None,
            has_error=lambda: False,
        )
        assert (
            native.encode_step_fast(
                [slotted_rsp], frame_seq=16, iter_first=3, iter_last=3, emit_time_ns=999
            )
            is None
        )

    class _SlottedSpecRes:
        __slots__ = (
            "_result",
            "_py_result",
            "is_final",
            "cached_tokens",
            "per_pos_drafted",
            "per_pos_accepted",
            "spec_dec_totals",
        )

        def __init__(self, raw: bytes, py_r: object) -> None:
            self._result = raw
            self._py_result = py_r
            self.is_final = False
            self.cached_tokens = 8
            self.per_pos_drafted = [0] * 16
            self.per_pos_accepted = [0] * 16
            self.spec_dec_totals = (0, 0)

    dict_spec_rsp = types.SimpleNamespace(
        client_id=201,
        request_id=201,
        result=types.SimpleNamespace(
            _result=raw_res_bytes,
            _py_result=py_res,
            is_final=False,
            cached_tokens=8,
            per_pos_drafted=[0] * 16,
            per_pos_accepted=[0] * 16,
            spec_dec_totals=(0, 0),
        ),
        error_msg=None,
        has_error=lambda: False,
    )
    slotted_spec_rsp = types.SimpleNamespace(
        client_id=201,
        request_id=201,
        result=_SlottedSpecRes(raw_res_bytes, py_res),
        error_msg=None,
        has_error=lambda: False,
    )
    for spec_ser_rsp in (dict_spec_rsp, slotted_spec_rsp):
        fast_spec_ser = native.encode_step_fast(
            [spec_ser_rsp],
            frame_seq=12,
            iter_first=3,
            iter_last=3,
            emit_time_ns=999,
            server_message=True,
        )
        assert isinstance(fast_spec_ser, bytes)
        assert fast_spec_ser == py_equiv

    # 6. decode_step_server_message_fast rejects types with tp_new == nullptr and bails to Python
    #    when beam rows have mismatched optional columns or duplicate seqs.
    with pytest.raises(TypeError):
        native.decode_step_server_message_fast(
            cpp_bytes,
            response_type=types.FunctionType,
            result_type=ZmqStepResult,
            finish_reasons=(ZmqFinishReason.NOT_FINISHED,),
            logprob_type=ZmqLogprob,
        )

    mismatched_beam_rows = [
        wc.FrameRow(handle=901, seq=0, tokens=[10], replace_from=0, lp_sampled=None),
        wc.FrameRow(handle=901, seq=1, tokens=[20], replace_from=0, lp_sampled=[-0.5]),
    ]
    mismatched_frame = pb.session_pb2.ServerMessage(
        frame=wc.encode_frame(mismatched_beam_rows, frame_seq=20, backend="python")
    ).SerializeToString()
    assert (
        native.decode_step_server_message_fast(
            mismatched_frame,
            response_type=ZmqStepResponse,
            result_type=ZmqStepResult,
            finish_reasons=(ZmqFinishReason.NOT_FINISHED,),
            logprob_type=ZmqLogprob,
            results_map={
                901: types.SimpleNamespace(
                    sampling_params=types.SimpleNamespace(
                        use_beam_search=True, logprobs_simple_format=False
                    )
                )
            },
        )
        is None
    )

    dup_beam_rows = [
        wc.FrameRow(handle=902, seq=0, tokens=[10], replace_from=0),
        wc.FrameRow(handle=902, seq=0, tokens=[11], replace_from=0),
    ]
    dup_frame = pb.session_pb2.ServerMessage(
        frame=wc.encode_frame(dup_beam_rows, frame_seq=21, backend="python")
    ).SerializeToString()
    assert (
        native.decode_step_server_message_fast(
            dup_frame,
            response_type=ZmqStepResponse,
            result_type=ZmqStepResult,
            finish_reasons=(ZmqFinishReason.NOT_FINISHED,),
            logprob_type=ZmqLogprob,
        )
        is None
    )

    # 7. Non-dict Mapping results_map (e.g. MappingProxyType) bails out of the C++ fast path
    #    so callers fall back to Python, which still coalesces beams and collapses simple_format.
    from tensorrt_llm.executor.zmq_wire.transport import ChannelTag, pack_raw_frame
    from tensorrt_llm.llmapi.engine_client.zmq_wire import proxy_decode_raw_frame

    proxy_results_map = types.MappingProxyType(results_map)
    assert (
        native.decode_step_server_message_fast(
            cpp_bytes,
            proxy_results_map,
            response_type=ZmqStepResponse,
            result_type=ZmqStepResult,
            finish_reasons=(ZmqFinishReason.NOT_FINISHED,),
            logprob_type=ZmqLogprob,
        )
        is None
    )

    fseq_proxy, dec_proxy, pre_fin_proxy = decode_step_server_message_bytes(
        cpp_bytes, results_map=proxy_results_map, backend="cpp"
    )
    assert fseq_proxy == 7
    assert pre_fin_proxy is False
    assert len(dec_proxy) == 4  # uncoalesced rows handed to Python post-processing

    hmac_key = b"test-hmac-key"
    signed_frame = pack_raw_frame(ChannelTag.SERVER_MESSAGE, 0, cpp_bytes, hmac_key)
    proxy_decoded = proxy_decode_raw_frame(signed_frame, hmac_key, results_map=proxy_results_map)
    assert proxy_decoded is not None
    assert len(proxy_decoded) == 3  # beam rows for client 103 coalesced identically to dict
    assert proxy_decoded[2].client_id == 103
    assert require_step_result(proxy_decoded[2]).output_token_ids == [[50], [60]]
    assert require_step_result(proxy_decoded[2]).log_probs[1][0][60].rank == 9
    assert math.isclose(
        require_step_result(proxy_decoded[2]).log_probs[1][0][60].logprob, -2.1, rel_tol=1e-5
    )

    proxy_results_map_simple = types.MappingProxyType(results_map_simple)
    assert (
        native.decode_step_server_message_fast(
            cpp_bytes,
            proxy_results_map_simple,
            response_type=ZmqStepResponse,
            result_type=ZmqStepResult,
            finish_reasons=(ZmqFinishReason.NOT_FINISHED,),
            logprob_type=ZmqLogprob,
        )
        is None
    )
    fseq_proxy_simple, _, pre_fin_proxy_simple = decode_step_server_message_bytes(
        cpp_bytes, results_map=proxy_results_map_simple, backend="cpp"
    )
    assert fseq_proxy_simple == 7
    assert pre_fin_proxy_simple is False
    proxy_decoded_simple = proxy_decode_raw_frame(
        signed_frame, hmac_key, results_map=proxy_results_map_simple
    )
    assert proxy_decoded_simple is not None
    assert len(proxy_decoded_simple) == 3
    assert math.isclose(
        require_step_result(proxy_decoded_simple[2]).log_probs[0][0], -0.4, rel_tol=1e-5
    )
    assert math.isclose(
        require_step_result(proxy_decoded_simple[2]).log_probs[1][0], -2.1, rel_tol=1e-5
    )

    # 8. Empty-string error_msg="" matches Response.has_error() (error_msg is not None) and bails
    #    out of encode_step_fast for both instance-dict and slotted responses.
    empty_err_rsp = types.SimpleNamespace(
        client_id=206,
        request_id=206,
        result=ZmqStepResult(
            is_final=False,
            is_request_done=False,
            output_token_ids=[[1]],
            finish_reasons=[ZmqFinishReason.NOT_FINISHED],
        ),
        error_msg="",
        has_error=lambda: True,
    )
    assert (
        native.encode_step_fast(
            [empty_err_rsp], frame_seq=22, iter_first=3, iter_last=3, emit_time_ns=999
        )
        is None
    )

    slotted_empty_err_rsp = ZmqStepResponse(
        client_id=207,
        request_id=207,
        result=ZmqStepResult(
            is_final=False,
            is_request_done=False,
            output_token_ids=[[2]],
            finish_reasons=[ZmqFinishReason.NOT_FINISHED],
        ),
        error_msg="",
    )
    assert (
        native.encode_step_fast(
            [slotted_empty_err_rsp], frame_seq=23, iter_first=3, iter_last=3, emit_time_ns=999
        )
        is None
    )


def test_step_fast_decode_strips_disagg_leading_nan_logprob(native: ModuleType) -> None:
    """decode_step_server_message_fast strips leading NaN logprob sentinel identically to Python."""
    import types

    from tensorrt_llm.executor.zmq_wire.codec import (
        ZmqFinishReason,
        ZmqLogprob,
        ZmqStepResponse,
        ZmqStepResult,
        decode_step_server_message_bytes,
        encode_step_responses_bytes,
    )
    from tensorrt_llm.executor.zmq_wire.transport import ChannelTag, pack_raw_frame
    from tensorrt_llm.llmapi.engine_client.zmq_wire import proxy_decode_raw_frame

    # Disaggregated generation_only omits logprobs for token 0: len(lp_seq) == len(tokens) - 1.
    # Cover both dict/top-k logprobs and simple float logprobs.
    rsps = [
        ZmqStepResponse(
            client_id=401,
            request_id=401,
            result=ZmqStepResult(
                is_final=False,
                is_request_done=False,
                sequence_index=0,
                output_token_ids=[[10, 11, 12]],
                log_probs=[
                    [
                        {
                            11: ZmqLogprob(logprob=-0.25, rank=1),
                            99: ZmqLogprob(logprob=-1.5, rank=2),
                        },
                        {12: ZmqLogprob(logprob=-0.75, rank=1)},
                    ]
                ],
                finish_reasons=[ZmqFinishReason.NOT_FINISHED],
                decoding_iter=2,
            ),
        ),
        ZmqStepResponse(
            client_id=402,
            request_id=402,
            result=ZmqStepResult(
                is_final=False,
                is_request_done=False,
                sequence_index=0,
                output_token_ids=[[20, 21]],
                log_probs=[[-0.5]],
                finish_reasons=[ZmqFinishReason.NOT_FINISHED],
                decoding_iter=2,
            ),
        ),
    ]

    wire_bytes = encode_step_responses_bytes(
        rsps, frame_seq=30, iter_first=2, iter_last=2, emit_time_ns=555, backend="python"
    )

    # Full dict/float format: C++ fast path must match Python reference decoder.
    fseq_cpp, dec_cpp, pre_fin_cpp = decode_step_server_message_bytes(wire_bytes, backend="cpp")
    fseq_py, dec_py, pre_fin_py = decode_step_server_message_bytes(wire_bytes, backend="python")
    assert fseq_cpp == fseq_py == 30
    assert pre_fin_cpp is True
    assert pre_fin_py is False
    assert len(dec_cpp) == len(dec_py) == 2

    # Client 401: dict/top-k logprobs have length 2 (aligned with tokens [11, 12]), no leading NaN.
    assert require_step_result(dec_cpp[0]).output_token_ids == [[10, 11, 12]]
    assert (
        len(require_step_result(dec_cpp[0]).log_probs[0])
        == len(require_step_result(dec_py[0]).log_probs[0])
        == 2
    )
    first_token_logprobs, second_token_logprobs = require_step_result(dec_cpp[0]).log_probs[0]
    assert isinstance(first_token_logprobs, dict)
    assert isinstance(second_token_logprobs, dict)
    assert set(first_token_logprobs) == {11, 99}
    assert math.isclose(first_token_logprobs[11].logprob, -0.25, rel_tol=1e-5)
    assert first_token_logprobs[11].rank == 1
    assert math.isclose(first_token_logprobs[99].logprob, -1.5, rel_tol=1e-5)
    assert math.isclose(second_token_logprobs[12].logprob, -0.75, rel_tol=1e-5)
    assert second_token_logprobs[12].rank == 1

    # Client 402: simple float logprobs have length 1 (aligned with token [21]), no leading NaN.
    assert require_step_result(dec_cpp[1]).output_token_ids == [[20, 21]]
    assert (
        len(require_step_result(dec_cpp[1]).log_probs[0])
        == len(require_step_result(dec_py[1]).log_probs[0])
        == 1
    )
    assert math.isclose(require_step_result(dec_cpp[1]).log_probs[0][0], -0.5, rel_tol=1e-5)

    # logprobs_simple_format=True: C++ fast path must also strip leading NaN and match Python.
    results_map_simple = {
        401: types.SimpleNamespace(
            sampling_params=types.SimpleNamespace(
                use_beam_search=False, logprobs_simple_format=True
            )
        ),
        402: types.SimpleNamespace(
            sampling_params=types.SimpleNamespace(
                use_beam_search=False, logprobs_simple_format=True
            )
        ),
    }
    _, dec_cpp_simple, pre_fin_simple = decode_step_server_message_bytes(
        wire_bytes, results_map=results_map_simple, backend="cpp"
    )
    assert pre_fin_simple is True
    assert len(require_step_result(dec_cpp_simple[0]).log_probs[0]) == 2
    assert math.isclose(require_step_result(dec_cpp_simple[0]).log_probs[0][0], -0.25, rel_tol=1e-5)
    assert math.isclose(require_step_result(dec_cpp_simple[0]).log_probs[0][1], -0.75, rel_tol=1e-5)
    assert len(require_step_result(dec_cpp_simple[1]).log_probs[0]) == 1
    assert math.isclose(require_step_result(dec_cpp_simple[1]).log_probs[0][0], -0.5, rel_tol=1e-5)

    # Compare against Python proxy_decode_raw_frame path (forced fallback via MappingProxyType).
    hmac_key = b"test-hmac-key"
    signed_frame = pack_raw_frame(ChannelTag.SERVER_MESSAGE, 0, wire_bytes, hmac_key)
    dec_py_simple = proxy_decode_raw_frame(
        signed_frame, hmac_key, results_map=types.MappingProxyType(results_map_simple)
    )
    assert dec_py_simple is not None
    assert len(dec_py_simple) == 2
    assert len(require_step_result(dec_py_simple[0]).log_probs[0]) == 2
    assert math.isclose(require_step_result(dec_py_simple[0]).log_probs[0][0], -0.25, rel_tol=1e-5)
    assert math.isclose(require_step_result(dec_py_simple[0]).log_probs[0][1], -0.75, rel_tol=1e-5)
    assert len(require_step_result(dec_py_simple[1]).log_probs[0]) == 1
    assert math.isclose(require_step_result(dec_py_simple[1]).log_probs[0][0], -0.5, rel_tol=1e-5)


def test_step_fast_decode_bails_on_repeated_nonzero_beam_seq(native: ModuleType) -> None:
    """Merged multi-iteration frame repeating a non-zero beam seq bails out of C++ fast path."""
    import types

    from tensorrt_llm.executor.zmq_wire.codec import (
        ZmqFinishReason,
        ZmqLogprob,
        ZmqStepResponse,
        ZmqStepResult,
        decode_step_server_message_bytes,
    )
    from tensorrt_llm.executor.zmq_wire.transport import ChannelTag, pack_raw_frame
    from tensorrt_llm.llmapi.engine_client.zmq_wire import proxy_decode_raw_frame

    # [beam 0 iter 1, beam 1 iter 1, beam 1 iter 2]: repeated seq=1 != anchor seq=0.
    rows = [
        wc.FrameRow(handle=950, seq=0, tokens=[100], replace_from=0, decoding_iter=1),
        wc.FrameRow(handle=950, seq=1, tokens=[200], replace_from=0, decoding_iter=1),
        wc.FrameRow(handle=950, seq=1, tokens=[201], replace_from=0, decoding_iter=2),
    ]
    raw_msg = pb.session_pb2.ServerMessage(
        frame=wc.encode_frame(rows, frame_seq=40, backend="python")
    ).SerializeToString()

    results_map = {
        950: types.SimpleNamespace(
            sampling_params=types.SimpleNamespace(
                use_beam_search=True, logprobs_simple_format=False
            )
        )
    }

    # C++ fast path must detect duplicate non-zero beam seq and bail (return None).
    assert (
        native.decode_step_server_message_fast(
            raw_msg,
            results_map,
            response_type=ZmqStepResponse,
            result_type=ZmqStepResult,
            finish_reasons=(ZmqFinishReason.NOT_FINISHED,),
            logprob_type=ZmqLogprob,
        )
        is None
    )

    # Also verify overflow tracking for repeated beam seq >= 64.
    rows_overflow = [
        wc.FrameRow(handle=951, seq=0, tokens=[10], replace_from=0, decoding_iter=1),
        wc.FrameRow(handle=951, seq=70, tokens=[20], replace_from=0, decoding_iter=1),
        wc.FrameRow(handle=951, seq=70, tokens=[21], replace_from=0, decoding_iter=2),
    ]
    raw_msg_overflow = pb.session_pb2.ServerMessage(
        frame=wc.encode_frame(rows_overflow, frame_seq=41, backend="python")
    ).SerializeToString()
    assert (
        native.decode_step_server_message_fast(
            raw_msg_overflow,
            None,
            response_type=ZmqStepResponse,
            result_type=ZmqStepResult,
            finish_reasons=(ZmqFinishReason.NOT_FINISHED,),
            logprob_type=ZmqLogprob,
        )
        is None
    )

    # End-to-end decode_step_server_message_bytes + proxy_decode_raw_frame produces two step
    # responses (first with 2 beams [beam0, beam1], second with [beam1]) rather than 3 beams.
    fseq, raw_rsps, pre_fin = decode_step_server_message_bytes(
        raw_msg, results_map=results_map, backend="cpp"
    )
    assert fseq == 40
    assert pre_fin is False
    assert len(raw_rsps) == 3

    hmac_key = b"test-hmac-key"
    signed_frame = pack_raw_frame(ChannelTag.SERVER_MESSAGE, 0, raw_msg, hmac_key)
    decoded = proxy_decode_raw_frame(signed_frame, hmac_key, results_map=results_map)
    assert decoded is not None
    assert len(decoded) == 2
    assert decoded[0].client_id == 950
    assert require_step_result(decoded[0]).output_token_ids == [[100], [200]]
    assert decoded[1].client_id == 950
    assert require_step_result(decoded[1]).output_token_ids == [[201]]


def test_step_fast_encode_ctx_chunk_stats_and_spec_dec(native: ModuleType) -> None:
    """encode_step_fast bails on unsuppressed ctx chunk stats, keeps non-final spec-dec fast."""
    import types

    from tensorrt_llm.executor.zmq_wire.codec import (
        ZmqFinishReason,
        ZmqStepResponse,
        ZmqStepResult,
        decode_step_server_message_bytes,
        encode_step_responses_bytes,
    )

    # 1. Default chunk sentinels (0, -1, 0) stay on the C++ fast path.
    default_chunk_rsp = ZmqStepResponse(
        client_id=501,
        request_id=501,
        result=ZmqStepResult(
            is_final=False,
            is_request_done=False,
            output_token_ids=[[11]],
            finish_reasons=[ZmqFinishReason.NOT_FINISHED],
            ctx_computed_tokens=0,
            ctx_first_begin=-1,
            ctx_num_chunks=0,
        ),
    )
    assert (
        native.encode_step_fast(
            [default_chunk_rsp], frame_seq=50, iter_first=1, iter_last=1, emit_time_ns=100
        )
        is not None
    )

    # 2. Non-final streaming response with ctx chunk stats bails and preserves counters via Python.
    chunk_rsp = ZmqStepResponse(
        client_id=502,
        request_id=502,
        result=ZmqStepResult(
            is_final=False,
            is_request_done=False,
            output_token_ids=[[12]],
            finish_reasons=[ZmqFinishReason.NOT_FINISHED],
            ctx_computed_tokens=128,
            ctx_first_begin=0,
            ctx_num_chunks=2,
        ),
    )
    assert (
        native.encode_step_fast(
            [chunk_rsp], frame_seq=51, iter_first=1, iter_last=1, emit_time_ns=100
        )
        is None
    )
    cpp_bytes = encode_step_responses_bytes(
        [chunk_rsp], frame_seq=51, iter_first=1, iter_last=1, emit_time_ns=100, backend="cpp"
    )
    py_bytes = encode_step_responses_bytes(
        [chunk_rsp], frame_seq=51, iter_first=1, iter_last=1, emit_time_ns=100, backend="python"
    )
    assert cpp_bytes == py_bytes
    fseq, dec, pre_fin = decode_step_server_message_bytes(cpp_bytes, backend="cpp")
    assert fseq == 51 and pre_fin is False and len(dec) == 1
    assert dec[0].result.ctx_computed_tokens == 128
    assert dec[0].result.ctx_first_begin == 0
    assert dec[0].result.ctx_num_chunks == 2

    # 3. ctx_first_begin == 0 alone (with other chunk fields 0) must still bail and preserve 0.
    first_begin_zero_rsp = ZmqStepResponse(
        client_id=503,
        request_id=503,
        result=ZmqStepResult(
            is_final=False,
            is_request_done=False,
            output_token_ids=[[13]],
            finish_reasons=[ZmqFinishReason.NOT_FINISHED],
            ctx_computed_tokens=0,
            ctx_first_begin=0,
            ctx_num_chunks=0,
        ),
    )
    assert (
        native.encode_step_fast(
            [first_begin_zero_rsp], frame_seq=52, iter_first=1, iter_last=1, emit_time_ns=100
        )
        is None
    )
    fb_bytes = encode_step_responses_bytes(
        [first_begin_zero_rsp],
        frame_seq=52,
        iter_first=1,
        iter_last=1,
        emit_time_ns=100,
        backend="cpp",
    )
    _, dec_fb, pre_fin_fb = decode_step_server_message_bytes(fb_bytes, backend="cpp")
    assert pre_fin_fb is False and len(dec_fb) == 1
    assert dec_fb[0].result.ctx_first_begin == 0

    # 4. Serialized LlmResult (dict-backed and slotted) with ctx chunk stats bails cleanly;
    #    default sentinels stay on the fast path; non-int sentinel safely bails without raising.
    raw_res_bytes = _pack_cpp_result_bytes(output_token_ids=[[14]], finish_reasons=[0])
    py_res = types.SimpleNamespace(_log_probs=None)

    ser_default_rsp = types.SimpleNamespace(
        client_id=504,
        request_id=504,
        result=types.SimpleNamespace(
            _result=raw_res_bytes,
            _py_result=py_res,
            is_final=False,
            ctx_computed_tokens=0,
            ctx_first_begin=-1,
            ctx_num_chunks=0,
        ),
        error_msg=None,
        has_error=lambda: False,
    )
    assert (
        native.encode_step_fast(
            [ser_default_rsp], frame_seq=53, iter_first=1, iter_last=1, emit_time_ns=100
        )
        is not None
    )

    ser_chunk_rsp = types.SimpleNamespace(
        client_id=505,
        request_id=505,
        result=types.SimpleNamespace(
            _result=raw_res_bytes,
            _py_result=py_res,
            is_final=False,
            ctx_computed_tokens=64,
            ctx_first_begin=32,
            ctx_num_chunks=1,
        ),
        error_msg=None,
        has_error=lambda: False,
    )
    assert (
        native.encode_step_fast(
            [ser_chunk_rsp], frame_seq=54, iter_first=1, iter_last=1, emit_time_ns=100
        )
        is None
    )

    class _SlottedChunkRes:
        __slots__ = ("_result", "_py_result", "is_final", "ctx_num_chunks")

        def __init__(self, raw: bytes, py_r: object) -> None:
            self._result = raw
            self._py_result = py_r
            self.is_final = False
            self.ctx_num_chunks = 2

    slotted_chunk_rsp = types.SimpleNamespace(
        client_id=506,
        request_id=506,
        result=_SlottedChunkRes(raw_res_bytes, py_res),
        error_msg=None,
        has_error=lambda: False,
    )
    assert (
        native.encode_step_fast(
            [slotted_chunk_rsp], frame_seq=55, iter_first=1, iter_last=1, emit_time_ns=100
        )
        is None
    )

    ser_nonint_rsp = types.SimpleNamespace(
        client_id=507,
        request_id=507,
        result=types.SimpleNamespace(
            _result=raw_res_bytes,
            _py_result=py_res,
            is_final=False,
            ctx_first_begin="0",
        ),
        error_msg=None,
        has_error=lambda: False,
    )
    assert (
        native.encode_step_fast(
            [ser_nonint_rsp], frame_seq=56, iter_first=1, iter_last=1, emit_time_ns=100
        )
        is None
    )

    # 5. Non-serialized non-final responses carrying non-zero spec-dec counters bail out of
    #    encode_step_fast so RowExtra.step_metrics.spec is emitted (matching Python byte-for-byte),
    #    while all-zero spec-dec placeholders stay on encode_step_fast and final responses preserve
    #    FinalInfo.spec.
    for spec_kwargs in (
        {"per_pos_drafted": [3, 2]},
        {"per_pos_accepted": [2, 1]},
        {"spec_dec_totals": (3, 5)},
    ):
        spec_rsp = ZmqStepResponse(
            client_id=508,
            request_id=508,
            result=ZmqStepResult(
                is_final=False,
                is_request_done=False,
                output_token_ids=[[15]],
                finish_reasons=[ZmqFinishReason.NOT_FINISHED],
                **spec_kwargs,
            ),
        )
        assert (
            native.encode_step_fast(
                [spec_rsp], frame_seq=57, iter_first=1, iter_last=1, emit_time_ns=100
            )
            is None
        )
        py_spec_bytes = encode_step_responses_bytes(
            [spec_rsp], frame_seq=57, iter_first=1, iter_last=1, emit_time_ns=100, backend="python"
        )
        cpp_spec_bytes = encode_step_responses_bytes(
            [spec_rsp], frame_seq=57, iter_first=1, iter_last=1, emit_time_ns=100, backend="cpp"
        )
        assert cpp_spec_bytes == py_spec_bytes

    zero_spec_rsp = ZmqStepResponse(
        client_id=508,
        request_id=508,
        result=ZmqStepResult(
            is_final=False,
            is_request_done=False,
            output_token_ids=[[15]],
            finish_reasons=[ZmqFinishReason.NOT_FINISHED],
            per_pos_drafted=[0] * 16,
            per_pos_accepted=[0] * 16,
            spec_dec_totals=(0, 0),
        ),
    )
    fast_zero_spec = native.encode_step_fast(
        [zero_spec_rsp], frame_seq=57, iter_first=1, iter_last=1, emit_time_ns=100
    )
    assert isinstance(fast_zero_spec, bytes)
    py_zero_spec = encode_step_responses_bytes(
        [zero_spec_rsp], frame_seq=57, iter_first=1, iter_last=1, emit_time_ns=100, backend="python"
    )
    assert fast_zero_spec == py_zero_spec
    assert (
        encode_step_responses_bytes(
            [zero_spec_rsp],
            frame_seq=57,
            iter_first=1,
            iter_last=1,
            emit_time_ns=100,
            backend="cpp",
        )
        == py_zero_spec
    )

    final_spec_rsp = ZmqStepResponse(
        client_id=509,
        request_id=509,
        result=ZmqStepResult(
            is_final=True,
            is_request_done=True,
            output_token_ids=[[15]],
            finish_reasons=[ZmqFinishReason.END_ID],
            per_pos_drafted=[3, 2],
            per_pos_accepted=[2, 1],
            spec_dec_totals=(3, 5),
        ),
    )
    assert (
        native.encode_step_fast(
            [final_spec_rsp], frame_seq=58, iter_first=1, iter_last=1, emit_time_ns=100
        )
        is None
    )
    final_spec_cpp = encode_step_responses_bytes(
        [final_spec_rsp], frame_seq=58, iter_first=1, iter_last=1, emit_time_ns=100, backend="cpp"
    )
    final_spec_py = encode_step_responses_bytes(
        [final_spec_rsp],
        frame_seq=58,
        iter_first=1,
        iter_last=1,
        emit_time_ns=100,
        backend="python",
    )
    assert final_spec_cpp == final_spec_py
    fseq_fs, dec_fs, pre_fin_fs = decode_step_server_message_bytes(final_spec_cpp, backend="cpp")
    assert fseq_fs == 58 and pre_fin_fs is False and len(dec_fs) == 1
    assert dec_fs[0].result.per_pos_drafted == [3, 2]
    assert dec_fs[0].result.per_pos_accepted == [2, 1]
    assert dec_fs[0].result.spec_dec_totals == (3, 5)


def test_step_fast_encode_suppress_ctx_chunks_cids(native: ModuleType) -> None:
    """suppress_ctx_chunks_cids keeps steady-state streaming decode rows on encode_step_fast."""
    import types

    from tensorrt_llm.executor.zmq_wire.codec import (
        ZmqFinishReason,
        ZmqLogprob,
        ZmqStepResponse,
        ZmqStepResult,
        encode_step_responses_bytes,
    )

    raw_res_bytes = _pack_cpp_result_bytes(
        output_token_ids=[[42]],
        finish_reasons=[0],
        decoding_iter=3,
        sequence_index=0,
    )
    py_res = types.SimpleNamespace(_log_probs=None)

    class _FakeSerializedStreamRes:
        def __init__(self, **extra_attrs: object) -> None:
            self._result: bytes | object = raw_res_bytes
            self._py_result: object = py_res
            self.is_final: bool = False
            self.is_request_done: bool = False
            self.cached_tokens: int = 4
            self.ctx_computed_tokens: int = 128
            self.ctx_first_begin: int = 0
            self.ctx_num_chunks: int = 2
            self.per_pos_drafted: list[int] = [0] * 16
            self.per_pos_accepted: list[int] = [0] * 16
            for key, val in extra_attrs.items():
                setattr(self, key, val)

        def deserialize(self) -> None:
            self._result = types.SimpleNamespace(
                is_final=self.is_final,
                is_sequence_final=False,
                output_token_ids=[[42]],
                finish_reasons=[0],
                decoding_iter=3,
                avg_decoded_tokens_per_iter=1.0,
                sequence_index=0,
            )

        def __getattr__(self, item: str) -> object:
            res = object.__getattribute__(self, "_result")
            return getattr(res, item)

    class _SlottedSerializedStreamRes:
        __slots__ = (
            "_result",
            "_py_result",
            "is_final",
            "is_request_done",
            "cached_tokens",
            "ctx_computed_tokens",
            "ctx_first_begin",
            "ctx_num_chunks",
            "per_pos_drafted",
            "per_pos_accepted",
            "prompt_logprobs",
        )

        def __init__(
            self,
            *,
            is_final: bool = False,
            prompt_logprobs: object = None,
        ) -> None:
            self._result: bytes = raw_res_bytes
            self._py_result: object = py_res
            self.is_final: bool = is_final
            self.is_request_done: bool = False
            self.cached_tokens: int = 4
            self.ctx_computed_tokens: int = 128
            self.ctx_first_begin: int = 0
            self.ctx_num_chunks: int = 2
            self.per_pos_drafted: list[int] = [0] * 16
            self.per_pos_accepted: list[int] = [0] * 16
            self.prompt_logprobs: object = prompt_logprobs

    cid_a = 910
    cid_b = 911
    cid_slotted = 912

    branch_a_rsp = types.SimpleNamespace(
        client_id=cid_a,
        request_id=cid_a,
        result=_FakeSerializedStreamRes(),
        error_msg=None,
        has_error=lambda: False,
    )
    branch_a_slotted_rsp = types.SimpleNamespace(
        client_id=cid_slotted,
        request_id=cid_slotted,
        result=_SlottedSerializedStreamRes(),
        error_msg=None,
        has_error=lambda: False,
    )
    branch_b_rsp = ZmqStepResponse(
        client_id=cid_b,
        request_id=cid_b,
        result=ZmqStepResult(
            is_final=False,
            is_request_done=False,
            sequence_index=0,
            output_token_ids=[[42]],
            finish_reasons=[ZmqFinishReason.NOT_FINISHED],
            decoding_iter=3,
            cached_tokens=4,
            avg_decoded_tokens_per_iter=1.0,
            ctx_computed_tokens=128,
            ctx_first_begin=0,
            ctx_num_chunks=2,
            per_pos_drafted=[0] * 16,
            per_pos_accepted=[0] * 16,
        ),
    )

    # 1. Without suppress_ctx_chunks_cids, or when cid is not in the set, all three bail.
    for rsp in (branch_a_rsp, branch_a_slotted_rsp, branch_b_rsp):
        assert (
            native.encode_step_fast(
                [rsp], frame_seq=90, iter_first=3, iter_last=3, emit_time_ns=500
            )
            is None
        )
        assert (
            native.encode_step_fast(
                [rsp],
                frame_seq=90,
                iter_first=3,
                iter_last=3,
                emit_time_ns=500,
                suppress_ctx_chunks_cids={99999},
            )
            is None
        )

    # 2. With suppress_ctx_chunks_cids containing the cid (set, frozenset, and tuple),
    #    Branch A (dict & slotted) and Branch B all stay on encode_step_fast, match Python
    #    byte-for-byte, and decode cleanly via decode_step_server_message_fast without bailing.
    for cid, rsp in (
        (cid_a, branch_a_rsp),
        (cid_slotted, branch_a_slotted_rsp),
        (cid_b, branch_b_rsp),
    ):
        plain_equiv = ZmqStepResponse(
            client_id=cid,
            request_id=cid,
            result=ZmqStepResult(
                is_final=False,
                is_request_done=False,
                sequence_index=0,
                output_token_ids=[[42]],
                finish_reasons=[ZmqFinishReason.NOT_FINISHED],
                decoding_iter=3,
                cached_tokens=4,
                avg_decoded_tokens_per_iter=1.0,
            ),
        )
        expected_bytes = encode_step_responses_bytes(
            [plain_equiv],
            frame_seq=91,
            iter_first=3,
            iter_last=3,
            emit_time_ns=500,
            backend="python",
        )
        if rsp is branch_b_rsp:
            py_suppressed_bytes = encode_step_responses_bytes(
                [rsp],
                frame_seq=91,
                iter_first=3,
                iter_last=3,
                emit_time_ns=500,
                suppress_ctx_chunks_cids={cid},
                backend="python",
            )
            cpp_suppressed_bytes = encode_step_responses_bytes(
                [rsp],
                frame_seq=91,
                iter_first=3,
                iter_last=3,
                emit_time_ns=500,
                suppress_ctx_chunks_cids={cid},
                backend="cpp",
            )
            assert py_suppressed_bytes == expected_bytes
            assert cpp_suppressed_bytes == expected_bytes

        for container in ({cid}, frozenset({cid}), (cid,)):
            fast_bytes = native.encode_step_fast(
                [rsp],
                frame_seq=91,
                iter_first=3,
                iter_last=3,
                emit_time_ns=500,
                suppress_ctx_chunks_cids=container,
            )
            assert isinstance(fast_bytes, bytes)
            assert fast_bytes == expected_bytes

            decoded_fast = native.decode_step_server_message_fast(
                fast_bytes,
                None,
                response_type=ZmqStepResponse,
                result_type=ZmqStepResult,
                finish_reasons=(ZmqFinishReason.NOT_FINISHED,),
                logprob_type=ZmqLogprob,
            )
            assert decoded_fast is not None
            dec_fseq, dec_rsps = decoded_fast
            assert dec_fseq == 91
            assert len(dec_rsps) == 1
            assert dec_rsps[0].client_id == cid
            assert dec_rsps[0].result.output_token_ids == [[42]]
            assert dec_rsps[0].result.decoding_iter == 3
            assert dec_rsps[0].result.cached_tokens == 4

    py_suppressed_a = encode_step_responses_bytes(
        [
            types.SimpleNamespace(
                client_id=cid_a,
                request_id=cid_a,
                result=_FakeSerializedStreamRes(),
                error_msg=None,
                has_error=lambda: False,
            )
        ],
        frame_seq=91,
        iter_first=3,
        iter_last=3,
        emit_time_ns=500,
        suppress_ctx_chunks_cids={cid_a},
        backend="python",
    )
    cpp_suppressed_a = encode_step_responses_bytes(
        [branch_a_rsp],
        frame_seq=91,
        iter_first=3,
        iter_last=3,
        emit_time_ns=500,
        suppress_ctx_chunks_cids={cid_a},
        backend="cpp",
    )
    assert cpp_suppressed_a == py_suppressed_a

    # 3. Even when cid is in suppress_ctx_chunks_cids, any other cold field (e.g.
    #    prompt_logprobs or is_final=True) still forces encode_step_fast to bail to Python.
    sample_plp = pb.output_pb2.PromptLogprobs(start=0, count=0)
    cold_with_suppressed_cid = [
        (
            cid_a,
            types.SimpleNamespace(
                client_id=cid_a,
                request_id=cid_a,
                result=_FakeSerializedStreamRes(prompt_logprobs=sample_plp),
                error_msg=None,
                has_error=lambda: False,
            ),
        ),
        (
            cid_a,
            types.SimpleNamespace(
                client_id=cid_a,
                request_id=cid_a,
                result=_FakeSerializedStreamRes(is_final=True),
                error_msg=None,
                has_error=lambda: False,
            ),
        ),
        (
            cid_slotted,
            types.SimpleNamespace(
                client_id=cid_slotted,
                request_id=cid_slotted,
                result=_SlottedSerializedStreamRes(prompt_logprobs=sample_plp),
                error_msg=None,
                has_error=lambda: False,
            ),
        ),
        (
            cid_slotted,
            types.SimpleNamespace(
                client_id=cid_slotted,
                request_id=cid_slotted,
                result=_SlottedSerializedStreamRes(is_final=True),
                error_msg=None,
                has_error=lambda: False,
            ),
        ),
        (
            cid_b,
            ZmqStepResponse(
                client_id=cid_b,
                request_id=cid_b,
                result=ZmqStepResult(
                    is_final=False,
                    is_request_done=False,
                    output_token_ids=[[42]],
                    finish_reasons=[ZmqFinishReason.NOT_FINISHED],
                    ctx_computed_tokens=128,
                    ctx_first_begin=0,
                    ctx_num_chunks=2,
                    prompt_logprobs=sample_plp,
                ),
            ),
        ),
        (
            cid_b,
            ZmqStepResponse(
                client_id=cid_b,
                request_id=cid_b,
                result=ZmqStepResult(
                    is_final=True,
                    is_request_done=True,
                    output_token_ids=[[42]],
                    finish_reasons=[ZmqFinishReason.END_ID],
                    ctx_computed_tokens=128,
                    ctx_first_begin=0,
                    ctx_num_chunks=2,
                ),
            ),
        ),
    ]
    for cid, cold_rsp in cold_with_suppressed_cid:
        assert (
            native.encode_step_fast(
                [cold_rsp],
                frame_seq=92,
                iter_first=3,
                iter_last=3,
                emit_time_ns=500,
                suppress_ctx_chunks_cids={cid},
            )
            is None
        )


def test_step_fast_encode_bails_on_non_serialized_is_sequence_final(native: ModuleType) -> None:
    """Non-serialized result with is_sequence_final=True bails and preserves ROW_FLAG_SEQ_FINAL."""
    import types

    from tensorrt_llm.executor.zmq_wire.codec import (
        decode_step_server_message_bytes,
        encode_step_responses_bytes,
    )

    seq_final_rsp = types.SimpleNamespace(
        client_id=601,
        request_id=601,
        result=types.SimpleNamespace(
            is_final=False,
            is_sequence_final=True,
            is_request_done=False,
            sequence_index=1,
            output_token_ids=[[77]],
            finish_reasons=[0],
            per_pos_drafted=[4, 3],
        ),
        error_msg=None,
        has_error=lambda: False,
    )
    assert (
        native.encode_step_fast(
            [seq_final_rsp], frame_seq=60, iter_first=2, iter_last=2, emit_time_ns=200
        )
        is None
    )

    cpp_bytes = encode_step_responses_bytes(
        [seq_final_rsp], frame_seq=60, iter_first=2, iter_last=2, emit_time_ns=200, backend="cpp"
    )
    py_bytes = encode_step_responses_bytes(
        [seq_final_rsp], frame_seq=60, iter_first=2, iter_last=2, emit_time_ns=200, backend="python"
    )
    assert cpp_bytes == py_bytes

    kind, parsed = wc.parse_server_message(cpp_bytes, backend="python")
    assert kind == "frame" and isinstance(parsed, wc.DecodedFrame) and len(parsed.rows) == 1
    assert (parsed.rows[0].row_flags & wc.ROW_FLAG_SEQ_FINAL) != 0
    assert (parsed.rows[0].row_flags & wc.ROW_FLAG_REQUEST_DONE) == 0

    fseq, dec, pre_fin = decode_step_server_message_bytes(cpp_bytes, backend="cpp")
    assert fseq == 60 and pre_fin is False and len(dec) == 1
    assert (require_step_result(dec[0]).row_flags & wc.ROW_FLAG_SEQ_FINAL) != 0
    assert require_step_result(dec[0]).is_final is True
    assert require_step_result(dec[0]).is_request_done is False
    assert require_step_result(dec[0]).output_token_ids == [[77]]
    assert dec[0].result.per_pos_drafted == [4, 3]

    # When is_sequence_final is False (and no cold fields), the fast path remains active.
    plain_rsp = types.SimpleNamespace(
        client_id=602,
        request_id=602,
        result=types.SimpleNamespace(
            is_final=False,
            is_sequence_final=False,
            is_request_done=False,
            sequence_index=0,
            output_token_ids=[[78]],
            finish_reasons=[0],
        ),
        error_msg=None,
        has_error=lambda: False,
    )
    assert (
        native.encode_step_fast(
            [plain_rsp], frame_seq=61, iter_first=2, iter_last=2, emit_time_ns=200
        )
        is not None
    )


def test_step_fast_decode_offline_mixed_beam_rows_match_python(native: ModuleType) -> None:
    """Offline decode (results_map=None) matches Python when non-beam row precedes a beam row."""
    import types

    from tensorrt_llm.executor.zmq_wire.codec import (
        ZmqFinishReason,
        ZmqLogprob,
        ZmqStepResponse,
        ZmqStepResult,
    )
    from tensorrt_llm.executor.zmq_wire.transport import ChannelTag, pack_raw_frame
    from tensorrt_llm.llmapi.engine_client.zmq_wire import proxy_decode_raw_frame

    hmac_key = b"test-hmac-key"

    # Case 1: row 0 is non-beam (NO_REPLACE_FROM), row 1 is beam (replace_from=0).
    # Must stay 2 separate responses (do NOT coalesce row 1 into row 0).
    mixed_rows = [
        wc.FrameRow(handle=960, seq=0, tokens=[10], replace_from=wc.NO_REPLACE_FROM),
        wc.FrameRow(handle=960, seq=1, tokens=[20], replace_from=0),
    ]
    mixed_msg = pb.session_pb2.ServerMessage(
        frame=wc.encode_frame(mixed_rows, frame_seq=70, backend="python")
    ).SerializeToString()

    fast_out = native.decode_step_server_message_fast(
        mixed_msg,
        None,
        response_type=ZmqStepResponse,
        result_type=ZmqStepResult,
        finish_reasons=(ZmqFinishReason.NOT_FINISHED,),
        logprob_type=ZmqLogprob,
    )
    assert fast_out is not None
    fseq, fast_rsps = fast_out
    assert fseq == 70
    assert len(fast_rsps) == 2
    assert fast_rsps[0].client_id == 960
    assert fast_rsps[0].result.sequence_index == 0
    assert fast_rsps[0].result.output_token_ids == [[10]]
    assert fast_rsps[0].result.replace_from == wc.NO_REPLACE_FROM
    assert fast_rsps[1].client_id == 960
    assert fast_rsps[1].result.sequence_index == 1
    assert fast_rsps[1].result.output_token_ids == [[20]]
    assert fast_rsps[1].result.replace_from == 0

    signed_mixed = pack_raw_frame(ChannelTag.SERVER_MESSAGE, 0, mixed_msg, hmac_key)
    cpp_proxy = proxy_decode_raw_frame(signed_mixed, hmac_key, results_map=None)
    py_proxy = proxy_decode_raw_frame(
        signed_mixed, hmac_key, results_map=types.MappingProxyType({})
    )
    assert cpp_proxy is not None and py_proxy is not None
    assert (
        [require_step_result(r).output_token_ids for r in cpp_proxy]
        == [require_step_result(r).output_token_ids for r in py_proxy]
        == [[[10]], [[20]]]
    )

    # Case 2: non-beam row 0 followed by two beam rows -> row 0 separate, rows 1 & 2 coalesced.
    three_rows = [
        wc.FrameRow(handle=961, seq=0, tokens=[10], replace_from=wc.NO_REPLACE_FROM),
        wc.FrameRow(handle=961, seq=1, tokens=[20], replace_from=0),
        wc.FrameRow(handle=961, seq=2, tokens=[30], replace_from=0),
    ]
    three_msg = pb.session_pb2.ServerMessage(
        frame=wc.encode_frame(three_rows, frame_seq=71, backend="python")
    ).SerializeToString()
    signed_three = pack_raw_frame(ChannelTag.SERVER_MESSAGE, 0, three_msg, hmac_key)
    cpp_three = proxy_decode_raw_frame(signed_three, hmac_key, results_map=None)
    py_three = proxy_decode_raw_frame(
        signed_three, hmac_key, results_map=types.MappingProxyType({})
    )
    assert cpp_three is not None and py_three is not None
    assert (
        [require_step_result(r).output_token_ids for r in cpp_three]
        == [require_step_result(r).output_token_ids for r in py_three]
        == [[[10]], [[20], [30]]]
    )

    # Case 3: beam row 0 followed by non-beam row 1 (different seq) -> coalesced into row 0,
    # matching Python's _is_beam_row(prev.result) check.
    rev_rows = [
        wc.FrameRow(handle=962, seq=0, tokens=[10], replace_from=0),
        wc.FrameRow(handle=962, seq=1, tokens=[20], replace_from=wc.NO_REPLACE_FROM),
    ]
    rev_msg = pb.session_pb2.ServerMessage(
        frame=wc.encode_frame(rev_rows, frame_seq=72, backend="python")
    ).SerializeToString()
    signed_rev = pack_raw_frame(ChannelTag.SERVER_MESSAGE, 0, rev_msg, hmac_key)
    cpp_rev = proxy_decode_raw_frame(signed_rev, hmac_key, results_map=None)
    py_rev = proxy_decode_raw_frame(signed_rev, hmac_key, results_map=types.MappingProxyType({}))
    assert cpp_rev is not None and py_rev is not None
    assert (
        [require_step_result(r).output_token_ids for r in cpp_rev]
        == [require_step_result(r).output_token_ids for r in py_rev]
        == [[[10], [20]]]
    )


def test_step_fast_encode_unranked_target_alongside_ranked_topk(native: ModuleType) -> None:
    """Unranked target token alongside ranked 1..k top-k matches Python byte-for-byte."""
    from tensorrt_llm.executor.zmq_wire.codec import (
        ZmqFinishReason,
        ZmqLogprob,
        ZmqStepResponse,
        ZmqStepResult,
        decode_step_server_message_bytes,
        encode_step_responses_bytes,
    )

    rsp = ZmqStepResponse(
        client_id=701,
        request_id=701,
        result=ZmqStepResult(
            is_final=False,
            is_request_done=False,
            sequence_index=0,
            output_token_ids=[[99]],
            log_probs=[
                [
                    {
                        10: ZmqLogprob(logprob=-0.1, rank=1),
                        20: ZmqLogprob(logprob=-0.2, rank=2),
                        99: ZmqLogprob(logprob=-5.0, rank=None),
                    }
                ]
            ],
            finish_reasons=[ZmqFinishReason.NOT_FINISHED],
            decoding_iter=1,
        ),
    )

    fast_bytes = native.encode_step_fast(
        [rsp],
        frame_seq=80,
        iter_first=1,
        iter_last=1,
        emit_time_ns=500,
        server_message=True,
    )
    assert fast_bytes is not None

    cpp_bytes = encode_step_responses_bytes(
        [rsp],
        frame_seq=80,
        iter_first=1,
        iter_last=1,
        emit_time_ns=500,
        backend="cpp",
    )
    py_bytes = encode_step_responses_bytes(
        [rsp],
        frame_seq=80,
        iter_first=1,
        iter_last=1,
        emit_time_ns=500,
        backend="python",
    )
    assert fast_bytes == cpp_bytes == py_bytes

    for backend in ("python", "cpp"):
        fseq, decoded, _ = decode_step_server_message_bytes(cpp_bytes, backend=backend)
        assert fseq == 80
        assert len(decoded) == 1
        lp_dict = require_step_result(decoded[0]).log_probs[0][0]
        assert isinstance(lp_dict, dict)
        assert set(lp_dict) == {10, 20, 99}
        assert lp_dict[10].rank == 1
        assert lp_dict[20].rank == 2
        assert lp_dict[99].rank is None
        assert math.isclose(lp_dict[10].logprob, -0.1, rel_tol=1e-5)
        assert math.isclose(lp_dict[20].logprob, -0.2, rel_tol=1e-5)
        assert math.isclose(lp_dict[99].logprob, -5.0, rel_tol=1e-5)


def test_step_fast_encode_serialized_result_extra_attrs_bail(native: ModuleType) -> None:
    """Serialized LlmResult with extra/disagg/request-done attributes bails and matches Python."""
    import types

    from tensorrt_llm.executor.zmq_wire.codec import RawTensor, encode_step_responses_bytes

    raw_res_bytes = _pack_cpp_result_bytes(
        output_token_ids=[[100]],
        finish_reasons=[0],
        decoding_iter=4,
        sequence_index=0,
    )

    class _FakeSerializedLlmResult:
        def __init__(self, **extra_attrs: object) -> None:
            self._result: bytes | object = raw_res_bytes
            self._py_result: object = types.SimpleNamespace(_log_probs=None)
            self.is_final: bool = False
            self.is_request_done: bool = False
            self.cached_tokens: int = 0
            for key, val in extra_attrs.items():
                setattr(self, key, val)

        def deserialize(self) -> None:
            self._result = types.SimpleNamespace(
                is_final=False,
                is_sequence_final=False,
                output_token_ids=[[100]],
                finish_reasons=[0],
                decoding_iter=4,
                avg_decoded_tokens_per_iter=1.0,
                sequence_index=0,
            )

        def __getattr__(self, item: str) -> object:
            res = object.__getattribute__(self, "_result")
            return getattr(res, item)

    def _make_rsp(client_id: int, **extra_attrs: object) -> types.SimpleNamespace:
        return types.SimpleNamespace(
            client_id=client_id,
            request_id=client_id,
            result=_FakeSerializedLlmResult(**extra_attrs),
            error_msg=None,
            has_error=lambda: False,
        )

    # Normal non-final serialized result (with is_request_done=False) stays on the C++ fast path.
    assert (
        native.encode_step_fast(
            [_make_rsp(800)],
            frame_seq=90,
            iter_first=4,
            iter_last=4,
            emit_time_ns=777,
            server_message=True,
        )
        is not None
    )

    sample_tensor = RawTensor(
        dtype=pb.common_pb2.DTYPE_F32,
        shape=(1, 2),
        data=struct.pack("<2f", 1.0, 2.0),
    )
    sample_handoff = wc.sign_handoff(
        pb.disagg_pb2.KvHandoff(disagg_request_id=801, ctx_engine_request_id=801)
    )
    sample_prompt_lp = pb.output_pb2.PromptLogprobs(start=0, count=0)

    encodable_cases: list[tuple[int, dict[str, object]]] = [
        (
            801,
            {
                "streaming_tensor_ranges": [
                    (
                        pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS,
                        "",
                        (0, 1),
                        sample_tensor,
                    )
                ]
            },
        ),
        (802, {"signed_handoff": sample_handoff}),
        (803, {"expanded_prompt_tokens": [1, 2, 3]}),
        (804, {"prompt_logprobs": sample_prompt_lp}),
        (805, {"is_request_done": True}),
    ]
    for idx, (cid, attrs) in enumerate(encodable_cases):
        rsp_fast = _make_rsp(cid, **attrs)
        assert (
            native.encode_step_fast(
                [rsp_fast],
                frame_seq=91 + idx,
                iter_first=4,
                iter_last=4,
                emit_time_ns=777,
                server_message=True,
            )
            is None
        )
        cpp_bytes = encode_step_responses_bytes(
            [_make_rsp(cid, **attrs)],
            frame_seq=91 + idx,
            iter_first=4,
            iter_last=4,
            emit_time_ns=777,
            backend="cpp",
        )
        py_bytes = encode_step_responses_bytes(
            [_make_rsp(cid, **attrs)],
            frame_seq=91 + idx,
            iter_first=4,
            iter_last=4,
            emit_time_ns=777,
            backend="python",
        )
        assert cpp_bytes == py_bytes

    # External tensor handle fields (valid, empty, and malformed) bail cleanly from
    # encode_step_fast: valid/empty descriptors match Python bytes, malformed descriptors raise.
    sample_nixl_handle = {
        "transport": "nixl",
        "dtype": "torch.float16",
        "shape": [1, 2],
        "strides": [2, 1],
        "byte_size": 4,
        "agent_name": "enc-0",
        "endpoint": "tcp://127.0.0.1:9000",
        "lease_id": "lease-1",
        "xfer_descriptor": b"desc",
    }
    handle_encodable_cases: list[tuple[int, dict[str, object]]] = [
        (806, {"mm_embedding_handles": []}),
        (807, {"mm_embedding_handles": [sample_nixl_handle]}),
        (808, {"mrope_position_ids_handle": sample_nixl_handle}),
        (809, {"mrope_position_deltas_handle": sample_nixl_handle}),
    ]
    for idx, (cid, attrs) in enumerate(handle_encodable_cases):
        assert (
            native.encode_step_fast(
                [_make_rsp(cid, **attrs)],
                frame_seq=96 + idx,
                iter_first=4,
                iter_last=4,
                emit_time_ns=777,
                server_message=True,
            )
            is None
        )
        cpp_bytes = encode_step_responses_bytes(
            [_make_rsp(cid, **attrs)],
            frame_seq=96 + idx,
            iter_first=4,
            iter_last=4,
            emit_time_ns=777,
            backend="cpp",
        )
        py_bytes = encode_step_responses_bytes(
            [_make_rsp(cid, **attrs)],
            frame_seq=96 + idx,
            iter_first=4,
            iter_last=4,
            emit_time_ns=777,
            backend="python",
        )
        assert cpp_bytes == py_bytes

    malformed_handle_cases: list[tuple[int, dict[str, object]]] = [
        (810, {"mm_embedding_handles": [{"handle": b"x"}]}),
        (811, {"mrope_position_ids_handle": {"handle": b"x"}}),
        (812, {"mrope_position_deltas_handle": {"handle": b"x"}}),
    ]
    for idx, (cid, attrs) in enumerate(malformed_handle_cases):
        assert (
            native.encode_step_fast(
                [_make_rsp(cid, **attrs)],
                frame_seq=100 + idx,
                iter_first=4,
                iter_last=4,
                emit_time_ns=777,
                server_message=True,
            )
            is None
        )
        for backend in ("cpp", "python"):
            with pytest.raises(TypeError, match="Unknown external tensor handle"):
                encode_step_responses_bytes(
                    [_make_rsp(cid, **attrs)],
                    frame_seq=100 + idx,
                    iter_first=4,
                    iter_last=4,
                    emit_time_ns=777,
                    backend=backend,
                )

    ctx_params = types.SimpleNamespace(req_id=813, first_gen_tokens=[100])
    assert (
        native.encode_step_fast(
            [_make_rsp(813, context_phase_params=ctx_params)],
            frame_seq=110,
            iter_first=4,
            iter_last=4,
            emit_time_ns=777,
            server_message=True,
        )
        is None
    )
    assert encode_step_responses_bytes(
        [_make_rsp(813, context_phase_params=ctx_params)],
        frame_seq=110,
        iter_first=4,
        iter_last=4,
        emit_time_ns=777,
        backend="cpp",
    ) == encode_step_responses_bytes(
        [_make_rsp(813, context_phase_params=ctx_params)],
        frame_seq=110,
        iter_first=4,
        iter_last=4,
        emit_time_ns=777,
        backend="python",
    )


def test_step_fast_encode_serialized_result_direct_tensor_and_perf_attrs_bail(
    native: ModuleType,
) -> None:
    """Serialized LlmResult with tensors or perf metrics placed on res directly bails to Python."""
    import types

    from tensorrt_llm.executor.zmq_wire.codec import RawTensor, encode_step_responses_bytes

    raw_res_bytes = _pack_cpp_result_bytes(
        output_token_ids=[[100]],
        finish_reasons=[0],
        decoding_iter=4,
        sequence_index=0,
    )
    sample_tensor = RawTensor(
        dtype=pb.common_pb2.DTYPE_F32,
        shape=(1, 2),
        data=struct.pack("<2f", 1.0, 2.0),
    )

    def _empty_py_result() -> types.SimpleNamespace:
        return types.SimpleNamespace(
            _log_probs=None,
            _context_logits=None,
            _generation_logits=None,
            _encoder_output=None,
            _additional_context_outputs=None,
            _additional_generation_outputs=None,
        )

    class _FakeSerializedLlmResult:
        def __init__(self, **extra_attrs: object) -> None:
            self._result: bytes | object = raw_res_bytes
            self._py_result: object = _empty_py_result()
            self.is_final: bool = False
            self.is_request_done: bool = False
            self.cached_tokens: int = 0
            for key, val in extra_attrs.items():
                setattr(self, key, val)

        def deserialize(self) -> None:
            self._result = types.SimpleNamespace(
                is_final=False,
                is_sequence_final=False,
                output_token_ids=[[100]],
                finish_reasons=[0],
                decoding_iter=4,
                avg_decoded_tokens_per_iter=1.0,
                sequence_index=0,
            )

        def __getattr__(self, item: str) -> object:
            res = object.__getattribute__(self, "_result")
            return getattr(res, item)

    class _SlottedSerializedResult:
        __slots__ = (
            "_result",
            "_py_result",
            "is_final",
            "is_request_done",
            "cached_tokens",
            "generation_logits",
            "context_logits",
            "encoder_output",
            "additional_context_outputs",
            "additional_generation_outputs",
            "request_perf_metrics",
        )

        def __init__(self, **extra_attrs: object) -> None:
            self._result: bytes = raw_res_bytes
            self._py_result: object = _empty_py_result()
            self.is_final: bool = False
            self.is_request_done: bool = False
            self.cached_tokens: int = 0
            self.generation_logits: object = None
            self.context_logits: object = None
            self.encoder_output: object = None
            self.additional_context_outputs: object = None
            self.additional_generation_outputs: object = None
            self.request_perf_metrics: object = None
            for key, val in extra_attrs.items():
                setattr(self, key, val)

    def _make_dict_rsp(client_id: int, **extra_attrs: object) -> types.SimpleNamespace:
        return types.SimpleNamespace(
            client_id=client_id,
            request_id=client_id,
            result=_FakeSerializedLlmResult(**extra_attrs),
            error_msg=None,
            has_error=lambda: False,
        )

    def _make_slotted_rsp(client_id: int, **extra_attrs: object) -> types.SimpleNamespace:
        return types.SimpleNamespace(
            client_id=client_id,
            request_id=client_id,
            result=_SlottedSerializedResult(**extra_attrs),
            error_msg=None,
            has_error=lambda: False,
        )

    # Baseline without any of the 6 fields stays on the C++ fast path (both dict and slotted).
    assert (
        native.encode_step_fast(
            [_make_dict_rsp(820)],
            frame_seq=120,
            iter_first=4,
            iter_last=4,
            emit_time_ns=888,
            server_message=True,
        )
        is not None
    )
    assert (
        native.encode_step_fast(
            [_make_slotted_rsp(821)],
            frame_seq=121,
            iter_first=4,
            iter_last=4,
            emit_time_ns=888,
            server_message=True,
        )
        is not None
    )

    sample_perf = types.SimpleNamespace(timing_metrics=None, kv_cache_metrics=None)
    direct_attr_cases: list[tuple[int, dict[str, object]]] = [
        (822, {"generation_logits": sample_tensor}),
        (823, {"context_logits": sample_tensor}),
        (824, {"encoder_output": sample_tensor}),
        (825, {"additional_context_outputs": {"hidden": sample_tensor}}),
        (826, {"additional_generation_outputs": {"hidden": sample_tensor}}),
        (827, {"request_perf_metrics": sample_perf}),
    ]
    for idx, (cid, attrs) in enumerate(direct_attr_cases):
        # Dict-backed serialized LlmResult: must bail to Python and match Python encoder bytes.
        assert (
            native.encode_step_fast(
                [_make_dict_rsp(cid, **attrs)],
                frame_seq=130 + idx,
                iter_first=4,
                iter_last=4,
                emit_time_ns=888,
                server_message=True,
            )
            is None
        )
        cpp_bytes = encode_step_responses_bytes(
            [_make_dict_rsp(cid, **attrs)],
            frame_seq=130 + idx,
            iter_first=4,
            iter_last=4,
            emit_time_ns=888,
            backend="cpp",
        )
        py_bytes = encode_step_responses_bytes(
            [_make_dict_rsp(cid, **attrs)],
            frame_seq=130 + idx,
            iter_first=4,
            iter_last=4,
            emit_time_ns=888,
            backend="python",
        )
        assert cpp_bytes == py_bytes

        # Slotted serialized result (resDict == nullptr): must also bail to Python.
        assert (
            native.encode_step_fast(
                [_make_slotted_rsp(cid + 10, **attrs)],
                frame_seq=140 + idx,
                iter_first=4,
                iter_last=4,
                emit_time_ns=888,
                server_message=True,
            )
            is None
        )


def test_step_fast_encode_serialized_result_overrides_and_stop_replace_parity(
    native: ModuleType,
) -> None:
    """Serialized LlmResult reads stop_index/replace_from and bails on direct field overrides."""
    import types

    from tensorrt_llm.executor.zmq_wire.codec import RawTensor, encode_step_responses_bytes

    raw_res_bytes = _pack_cpp_result_bytes(
        output_token_ids=[[100]],
        finish_reasons=[0],
        decoding_iter=4,
        sequence_index=0,
    )
    sample_tensor = RawTensor(
        dtype=pb.common_pb2.DTYPE_F32,
        shape=(1, 2),
        data=struct.pack("<2f", 1.0, 2.0),
    )

    def _empty_py_result() -> types.SimpleNamespace:
        return types.SimpleNamespace(
            _log_probs=None,
            _context_logits=None,
            _generation_logits=None,
            _first_gen_log_probs=None,
            _mrope_position_ids=None,
            _mrope_position_deltas=None,
            _encoder_output=None,
            _additional_context_outputs=None,
            _additional_generation_outputs=None,
        )

    class _FakeSerializedLlmResult:
        def __init__(self, **extra_attrs: object) -> None:
            self._result: bytes | object = raw_res_bytes
            self._py_result: object = _empty_py_result()
            self.is_final: bool = False
            self.is_request_done: bool = False
            self.cached_tokens: int = 0
            for key, val in extra_attrs.items():
                setattr(self, key, val)

        def deserialize(self) -> None:
            self._result = types.SimpleNamespace(
                is_final=False,
                is_sequence_final=False,
                output_token_ids=[[100]],
                finish_reasons=[0],
                decoding_iter=4,
                avg_decoded_tokens_per_iter=1.0,
                sequence_index=0,
            )

        def __getattr__(self, item: str) -> object:
            res = object.__getattribute__(self, "_result")
            return getattr(res, item)

    class _SlottedSerializedOverrideResult:
        __slots__ = (
            "_result",
            "_py_result",
            "is_final",
            "is_request_done",
            "cached_tokens",
            "stop_index",
            "replace_from",
            "first_gen_log_probs",
            "first_gen_logits",
            "mrope_position_ids",
            "mrope_position_deltas",
        )

        def __init__(self, **extra_attrs: object) -> None:
            self._result: bytes = raw_res_bytes
            self._py_result: object = _empty_py_result()
            self.is_final: bool = False
            self.is_request_done: bool = False
            self.cached_tokens: int = 0
            self.stop_index: object = None
            self.replace_from: object = None
            self.first_gen_log_probs: object = None
            self.first_gen_logits: object = None
            self.mrope_position_ids: object = None
            self.mrope_position_deltas: object = None
            for key, val in extra_attrs.items():
                setattr(self, key, val)

    def _make_dict_rsp(client_id: int, **extra_attrs: object) -> types.SimpleNamespace:
        return types.SimpleNamespace(
            client_id=client_id,
            request_id=client_id,
            result=_FakeSerializedLlmResult(**extra_attrs),
            error_msg=None,
            has_error=lambda: False,
        )

    def _make_slotted_rsp(client_id: int, **extra_attrs: object) -> types.SimpleNamespace:
        return types.SimpleNamespace(
            client_id=client_id,
            request_id=client_id,
            result=_SlottedSerializedOverrideResult(**extra_attrs),
            error_msg=None,
            has_error=lambda: False,
        )

    # 1. stop_index=2 and replace_from=0 stay on the C++ fast path and match Python byte-for-byte.
    fast_stop_repl = native.encode_step_fast(
        [_make_dict_rsp(840, stop_index=2, replace_from=0)],
        frame_seq=150,
        iter_first=4,
        iter_last=4,
        emit_time_ns=888,
        server_message=True,
    )
    assert fast_stop_repl is not None
    cpp_stop_repl = encode_step_responses_bytes(
        [_make_dict_rsp(840, stop_index=2, replace_from=0)],
        frame_seq=150,
        iter_first=4,
        iter_last=4,
        emit_time_ns=888,
        backend="cpp",
    )
    py_stop_repl = encode_step_responses_bytes(
        [_make_dict_rsp(840, stop_index=2, replace_from=0)],
        frame_seq=150,
        iter_first=4,
        iter_last=4,
        emit_time_ns=888,
        backend="python",
    )
    assert fast_stop_repl == cpp_stop_repl == py_stop_repl

    slotted_stop_repl = native.encode_step_fast(
        [_make_slotted_rsp(840, stop_index=2, replace_from=0)],
        frame_seq=150,
        iter_first=4,
        iter_last=4,
        emit_time_ns=888,
        server_message=True,
    )
    assert slotted_stop_repl == py_stop_repl

    # 2. Direct res.__dict__ overrides for first_gen_log_probs / first_gen_logits /
    #    mrope_position_ids / mrope_position_deltas / log_probs / cum_log_probs bail to Python
    #    and match Python encoder bytes.
    dict_override_cases: list[tuple[int, dict[str, object]]] = [
        (841, {"first_gen_log_probs": [-0.3]}),
        (842, {"first_gen_logits": sample_tensor}),
        (843, {"mrope_position_ids": sample_tensor}),
        (844, {"mrope_position_deltas": sample_tensor}),
        (845, {"log_probs": [[-0.25]]}),
        (846, {"cum_log_probs": [-0.25]}),
    ]
    for idx, (cid, attrs) in enumerate(dict_override_cases):
        assert (
            native.encode_step_fast(
                [_make_dict_rsp(cid, **attrs)],
                frame_seq=160 + idx,
                iter_first=4,
                iter_last=4,
                emit_time_ns=888,
                server_message=True,
            )
            is None
        )
        cpp_bytes = encode_step_responses_bytes(
            [_make_dict_rsp(cid, **attrs)],
            frame_seq=160 + idx,
            iter_first=4,
            iter_last=4,
            emit_time_ns=888,
            backend="cpp",
        )
        py_bytes = encode_step_responses_bytes(
            [_make_dict_rsp(cid, **attrs)],
            frame_seq=160 + idx,
            iter_first=4,
            iter_last=4,
            emit_time_ns=888,
            backend="python",
        )
        assert cpp_bytes == py_bytes

    # 3. Slotted serialized results also bail for first_gen_log_probs / first_gen_logits /
    #    mrope_position_ids / mrope_position_deltas.
    slotted_bail_cases: list[tuple[int, dict[str, object]]] = [
        (851, {"first_gen_log_probs": [-0.3]}),
        (852, {"first_gen_logits": sample_tensor}),
        (853, {"mrope_position_ids": sample_tensor}),
        (854, {"mrope_position_deltas": sample_tensor}),
    ]
    for idx, (cid, attrs) in enumerate(slotted_bail_cases):
        assert (
            native.encode_step_fast(
                [_make_slotted_rsp(cid, **attrs)],
                frame_seq=170 + idx,
                iter_first=4,
                iter_last=4,
                emit_time_ns=888,
                server_message=True,
            )
            is None
        )


def test_step_fast_decode_simple_logprobs_uses_topk_over_nan_or_mismatched_sampled(
    native: ModuleType,
) -> None:
    """decode_step_server_message_fast simple_format matches Python when lp_sampled is NaN/stale."""
    import types

    from tensorrt_llm.executor.zmq_wire.codec import (
        ZmqFinishReason,
        ZmqLogprob,
        ZmqStepResponse,
        ZmqStepResult,
        decode_step_server_message_bytes,
    )
    from tensorrt_llm.executor.zmq_wire.transport import ChannelTag, pack_raw_frame
    from tensorrt_llm.llmapi.engine_client.zmq_wire import proxy_decode_raw_frame

    # Token 0 has a valid lp_sampled (-0.10) so the row is considered sampledPresent.
    # Token 1 (tokId=42) has lp_sampled=NaN while lp_topk contains (42, -0.42).
    # Token 2 (tokId=43) has lp_sampled=-9.99 (mismatched) while lp_topk contains (43, -0.42).
    row = wc.FrameRow(
        handle=970,
        seq=0,
        tokens=[41, 42, 43],
        lp_sampled=[-0.10, float("nan"), -9.99],
        lp_topk=[
            [(41, -0.10), (99, -1.20)],
            [(98, -1.50), (42, -0.42)],
            [(43, -0.42), (97, -1.80)],
        ],
    )
    raw_msg = pb.session_pb2.ServerMessage(
        frame=wc.encode_frame([row], frame_seq=180, backend="python")
    ).SerializeToString()

    results_map = {
        970: types.SimpleNamespace(
            sampling_params=types.SimpleNamespace(
                use_beam_search=False, logprobs_simple_format=True
            )
        )
    }
    fast_out = native.decode_step_server_message_fast(
        raw_msg,
        results_map,
        response_type=ZmqStepResponse,
        result_type=ZmqStepResult,
        finish_reasons=(ZmqFinishReason.NOT_FINISHED,),
        logprob_type=ZmqLogprob,
    )
    assert fast_out is not None
    fseq_fast, dec_fast = fast_out
    assert fseq_fast == 180
    assert len(dec_fast) == 1
    cpp_lps = dec_fast[0].result.log_probs[0]
    assert len(cpp_lps) == 3
    assert math.isclose(cpp_lps[0], -0.10, rel_tol=1e-5)
    assert math.isclose(cpp_lps[1], -0.42, rel_tol=1e-5)
    assert math.isclose(cpp_lps[2], -0.42, rel_tol=1e-5)

    # Compare against the pure-Python proxy_decode_raw_frame path (forced via MappingProxyType).
    hmac_key = b"test-hmac-key"
    signed_frame = pack_raw_frame(ChannelTag.SERVER_MESSAGE, 0, raw_msg, hmac_key)
    dec_py = proxy_decode_raw_frame(
        signed_frame, hmac_key, results_map=types.MappingProxyType(results_map)
    )
    assert dec_py is not None and len(dec_py) == 1
    py_lps = require_step_result(dec_py[0]).log_probs[0]
    assert len(py_lps) == 3
    for got, want in zip(cpp_lps, py_lps):
        assert math.isclose(got, want, rel_tol=1e-5)

    # Verify decode_step_server_message_bytes uses the C++ fast path and matches Python.
    _, dec_cpp_helper, pre_fin = decode_step_server_message_bytes(
        raw_msg, results_map=results_map, backend="cpp"
    )
    assert pre_fin is True
    assert len(dec_cpp_helper) == 1
    for got, want in zip(require_step_result(dec_cpp_helper[0]).log_probs[0], py_lps):
        assert math.isclose(got, want, rel_tol=1e-5)


def test_step_fast_decode_bails_on_out_of_order_beam_rows(native: ModuleType) -> None:
    """Out-of-order beam rows [seq=1, seq=0] bail out of C++ fast path so Python sorts them."""
    import types

    from tensorrt_llm.executor.zmq_wire.codec import (
        ZmqFinishReason,
        ZmqLogprob,
        ZmqStepResponse,
        ZmqStepResult,
        decode_step_server_message_bytes,
    )

    out_of_order_rows = [
        wc.FrameRow(handle=980, seq=1, tokens=[200], replace_from=0, decoding_iter=1),
        wc.FrameRow(handle=980, seq=0, tokens=[100], replace_from=0, decoding_iter=1),
    ]
    raw_msg = pb.session_pb2.ServerMessage(
        frame=wc.encode_frame(out_of_order_rows, frame_seq=190, backend="python")
    ).SerializeToString()

    results_map = {
        980: types.SimpleNamespace(
            sampling_params=types.SimpleNamespace(
                use_beam_search=True, logprobs_simple_format=False
            )
        )
    }

    assert (
        native.decode_step_server_message_fast(
            raw_msg,
            results_map,
            response_type=ZmqStepResponse,
            result_type=ZmqStepResult,
            finish_reasons=(ZmqFinishReason.NOT_FINISHED,),
            logprob_type=ZmqLogprob,
        )
        is None
    )
    # Offline decode (results_map=None) must also bail on out-of-order beam rows.
    assert (
        native.decode_step_server_message_fast(
            raw_msg,
            None,
            response_type=ZmqStepResponse,
            result_type=ZmqStepResult,
            finish_reasons=(ZmqFinishReason.NOT_FINISHED,),
            logprob_type=ZmqLogprob,
        )
        is None
    )

    fseq, raw_rsps, pre_fin = decode_step_server_message_bytes(
        raw_msg, results_map=results_map, backend="cpp"
    )
    assert fseq == 190
    assert pre_fin is False
    assert len(raw_rsps) == 2


def test_step_fast_encode_non_serialized_cold_attrs_bail(native: ModuleType) -> None:
    """Non-serialized results with first-gen / mRoPE / prompt-logprob attrs bail to Python."""
    import types

    from tensorrt_llm.executor.zmq_wire.codec import (
        RawTensor,
        ZmqFinishReason,
        ZmqStepResponse,
        ZmqStepResult,
        encode_step_responses_bytes,
    )

    sample_tensor = RawTensor(
        dtype=pb.common_pb2.DTYPE_F32,
        shape=(1, 2),
        data=struct.pack("<2f", 1.0, 2.0),
    )

    def _make_ns_rsp(client_id: int, **extra_attrs: object) -> types.SimpleNamespace:
        res_kwargs: dict[str, object] = {
            "is_final": False,
            "is_sequence_final": False,
            "is_request_done": False,
            "sequence_index": 0,
            "output_token_ids": [[101]],
            "finish_reasons": [0],
        }
        res_kwargs.update(extra_attrs)
        return types.SimpleNamespace(
            client_id=client_id,
            request_id=client_id,
            result=types.SimpleNamespace(**res_kwargs),
            error_msg=None,
            has_error=lambda: False,
        )

    # Positive control: plain non-serialized results stay on the C++ fast path.
    baseline_zmq_rsp = ZmqStepResponse(
        client_id=860,
        request_id=860,
        result=ZmqStepResult(
            is_final=False,
            is_request_done=False,
            output_token_ids=[[101]],
            finish_reasons=[ZmqFinishReason.NOT_FINISHED],
        ),
    )
    assert (
        native.encode_step_fast(
            [baseline_zmq_rsp],
            frame_seq=200,
            iter_first=1,
            iter_last=1,
            emit_time_ns=900,
            server_message=True,
        )
        is not None
    )
    assert (
        native.encode_step_fast(
            [_make_ns_rsp(861)],
            frame_seq=201,
            iter_first=1,
            iter_last=1,
            emit_time_ns=900,
            server_message=True,
        )
        is not None
    )

    # 1. ZmqStepResult (slotted) with first_gen / mRoPE fields must bail to Python.
    zmq_bail_cases: list[tuple[int, dict[str, object]]] = [
        (862, {"first_gen_log_probs": [-0.3]}),
        (863, {"first_gen_logits": [sample_tensor]}),
        (864, {"mrope_position_ids": sample_tensor}),
        (865, {"mrope_position_deltas": sample_tensor}),
    ]
    for idx, (cid, attrs) in enumerate(zmq_bail_cases):
        rsp = ZmqStepResponse(
            client_id=cid,
            request_id=cid,
            result=ZmqStepResult(
                is_final=False,
                is_request_done=False,
                output_token_ids=[[101]],
                finish_reasons=[ZmqFinishReason.NOT_FINISHED],
                **attrs,
            ),
        )
        assert (
            native.encode_step_fast(
                [rsp],
                frame_seq=210 + idx,
                iter_first=1,
                iter_last=1,
                emit_time_ns=900,
                server_message=True,
            )
            is None
        )
        assert encode_step_responses_bytes(
            [rsp],
            frame_seq=210 + idx,
            iter_first=1,
            iter_last=1,
            emit_time_ns=900,
            backend="cpp",
        ) == encode_step_responses_bytes(
            [rsp],
            frame_seq=210 + idx,
            iter_first=1,
            iter_last=1,
            emit_time_ns=900,
            backend="python",
        )

    # 2. SimpleNamespace (dict-backed non-serialized result) must bail for all 6 cold fields.
    ns_bail_cases: list[tuple[int, dict[str, object]]] = [
        (870, {"first_gen_log_probs": [-0.3]}),
        (871, {"first_gen_logits": [sample_tensor]}),
        (872, {"mrope_position_ids": sample_tensor}),
        (873, {"mrope_position_deltas": sample_tensor}),
        (874, {"context_prompt_logprob_rows": [[(1, -0.2)]]}),
        (875, {"context_prompt_last_logprobs": [-0.2]}),
    ]
    for idx, (cid, attrs) in enumerate(ns_bail_cases):
        rsp = _make_ns_rsp(cid, **attrs)
        assert (
            native.encode_step_fast(
                [rsp],
                frame_seq=220 + idx,
                iter_first=1,
                iter_last=1,
                emit_time_ns=900,
                server_message=True,
            )
            is None
        )


def test_step_fast_decode_multibeam_merges_row_metadata_matching_python(
    native: ModuleType,
) -> None:
    """decode_step_server_message_fast merges all 5 row metadata fields identically to Python."""
    import types

    from tensorrt_llm.executor.zmq_wire.codec import (
        ZmqFinishReason,
        ZmqLogprob,
        ZmqStepResponse,
        ZmqStepResult,
    )
    from tensorrt_llm.executor.zmq_wire.transport import ChannelTag, pack_raw_frame
    from tensorrt_llm.llmapi.engine_client.zmq_wire import proxy_decode_raw_frame

    hmac_key = b"test-hmac-key"
    results_map = {
        990: types.SimpleNamespace(
            sampling_params=types.SimpleNamespace(
                use_beam_search=True, logprobs_simple_format=False
            )
        ),
        991: types.SimpleNamespace(
            sampling_params=types.SimpleNamespace(
                use_beam_search=True, logprobs_simple_format=False
            )
        ),
    }

    # Case 1: 2-beam frame without RowExtra where beam 0 has defaults/sentinels and beam 1
    # carries updated stop_index, replace_from, decoding_iter, cached_tokens, and row_flags.
    two_beam_rows = [
        wc.FrameRow(
            handle=990,
            seq=0,
            tokens=[10],
            stop_index=wc.NO_STOP_INDEX,
            replace_from=wc.NO_REPLACE_FROM,
            decoding_iter=3,
            cached_tokens=0,
            row_flags=0,
        ),
        wc.FrameRow(
            handle=990,
            seq=1,
            tokens=[20],
            stop_index=2,
            replace_from=0,
            decoding_iter=4,
            cached_tokens=16,
            row_flags=wc.ROW_FLAG_SEQ_FINAL,
        ),
    ]
    raw_msg_2 = pb.session_pb2.ServerMessage(
        frame=wc.encode_frame(two_beam_rows, frame_seq=230, backend="python")
    ).SerializeToString()

    fast_out_2 = native.decode_step_server_message_fast(
        raw_msg_2,
        results_map,
        response_type=ZmqStepResponse,
        result_type=ZmqStepResult,
        finish_reasons=(ZmqFinishReason.NOT_FINISHED,),
        logprob_type=ZmqLogprob,
    )
    assert fast_out_2 is not None
    fseq_2, fast_rsps_2 = fast_out_2
    assert fseq_2 == 230
    assert len(fast_rsps_2) == 1
    fast_res_2 = fast_rsps_2[0].result
    assert fast_res_2.output_token_ids == [[10], [20]]
    assert fast_res_2.stop_index == 2
    assert fast_res_2.replace_from == 0
    assert fast_res_2.decoding_iter == 4
    assert fast_res_2.cached_tokens == 16
    assert fast_res_2.row_flags == wc.ROW_FLAG_SEQ_FINAL
    assert fast_res_2.is_request_done is False
    assert fast_res_2.is_final is False

    signed_2 = pack_raw_frame(ChannelTag.SERVER_MESSAGE, 0, raw_msg_2, hmac_key)
    cpp_proxy_2 = proxy_decode_raw_frame(signed_2, hmac_key, results_map=results_map)
    py_proxy_2 = proxy_decode_raw_frame(
        signed_2, hmac_key, results_map=types.MappingProxyType(results_map)
    )
    assert cpp_proxy_2 is not None and py_proxy_2 is not None
    assert len(cpp_proxy_2) == len(py_proxy_2) == 1
    for attr in (
        "output_token_ids",
        "sequence_index",
        "stop_index",
        "replace_from",
        "decoding_iter",
        "cached_tokens",
        "row_flags",
        "is_request_done",
        "is_final",
    ):
        assert getattr(require_step_result(cpp_proxy_2[0]), attr) == getattr(
            require_step_result(py_proxy_2[0]), attr
        )

    # Case 2: 3-beam frame verifying max semantics (cached_tokens, decoding_iter),
    # bitwise OR (row_flags), and first-non-sentinel preservation (stop_index, replace_from).
    three_beam_rows = [
        wc.FrameRow(
            handle=991,
            seq=0,
            tokens=[100],
            stop_index=wc.NO_STOP_INDEX,
            replace_from=wc.NO_REPLACE_FROM,
            decoding_iter=3,
            cached_tokens=4,
            row_flags=0,
        ),
        wc.FrameRow(
            handle=991,
            seq=1,
            tokens=[200],
            stop_index=2,
            replace_from=1,
            decoding_iter=5,
            cached_tokens=16,
            row_flags=wc.ROW_FLAG_SEQ_FINAL,
        ),
        wc.FrameRow(
            handle=991,
            seq=2,
            tokens=[300],
            stop_index=7,
            replace_from=3,
            decoding_iter=2,
            cached_tokens=8,
            row_flags=wc.ROW_FLAG_REQUEST_DONE,
        ),
    ]
    raw_msg_3 = pb.session_pb2.ServerMessage(
        frame=wc.encode_frame(three_beam_rows, frame_seq=231, backend="python")
    ).SerializeToString()

    signed_3 = pack_raw_frame(ChannelTag.SERVER_MESSAGE, 0, raw_msg_3, hmac_key)
    cpp_proxy_3 = proxy_decode_raw_frame(signed_3, hmac_key, results_map=results_map)
    py_proxy_3 = proxy_decode_raw_frame(
        signed_3, hmac_key, results_map=types.MappingProxyType(results_map)
    )
    assert cpp_proxy_3 is not None and py_proxy_3 is not None
    assert len(cpp_proxy_3) == len(py_proxy_3) == 1
    assert require_step_result(cpp_proxy_3[0]).stop_index == 2
    assert require_step_result(cpp_proxy_3[0]).replace_from == 1
    assert require_step_result(cpp_proxy_3[0]).decoding_iter == 5
    assert require_step_result(cpp_proxy_3[0]).cached_tokens == 16
    assert require_step_result(cpp_proxy_3[0]).row_flags == (
        wc.ROW_FLAG_SEQ_FINAL | wc.ROW_FLAG_REQUEST_DONE
    )
    assert require_step_result(cpp_proxy_3[0]).is_request_done is True
    assert require_step_result(cpp_proxy_3[0]).is_final is True
    for attr in (
        "output_token_ids",
        "sequence_index",
        "stop_index",
        "replace_from",
        "decoding_iter",
        "cached_tokens",
        "row_flags",
        "is_request_done",
        "is_final",
    ):
        assert getattr(require_step_result(cpp_proxy_3[0]), attr) == getattr(
            require_step_result(py_proxy_3[0]), attr
        )


def test_step_fast_encode_dict_logprob_descriptor_rank_and_logprob_parity(
    native: ModuleType,
) -> None:
    """Dict-backed Logprob-like objects with @property/class-attr rank or logprob match Python."""
    from tensorrt_llm.executor.zmq_wire.codec import (
        ZmqFinishReason,
        ZmqStepResponse,
        ZmqStepResult,
        decode_step_server_message_bytes,
        encode_step_responses_bytes,
    )

    class _PropertyRankLogprob:
        def __init__(self, logprob: float, rank: int | None) -> None:
            self.logprob = logprob
            self._rank = rank

        @property
        def rank(self) -> int | None:
            return self._rank

    class _ClassAttrRankLogprob:
        rank: int = 7

        def __init__(self, logprob: float) -> None:
            self.logprob = logprob

    class _PropertyLogprobAndRank:
        def __init__(self, logprob: float, rank: int | None) -> None:
            self._logprob = logprob
            self._rank = rank

        @property
        def logprob(self) -> float:
            return self._logprob

        @property
        def rank(self) -> int | None:
            return self._rank

    class _PropertyLogprobDictRank:
        def __init__(self, logprob: float, rank: int | None) -> None:
            self._logprob = logprob
            self.rank = rank

        @property
        def logprob(self) -> float:
            return self._logprob

    # Token 0: target 60 is out-of-top-k (rank=9 via @property), top-k entries mix @property
    # logprob/rank with instance-__dict__ attributes.
    # Token 1: single-entry k=0 dict with target rank=7 from a class attribute.
    # Token 2: @property rank returning None alongside a ranked top-k candidate.
    rsp = ZmqStepResponse(
        client_id=710,
        request_id=710,
        result=ZmqStepResult(
            is_final=False,
            is_request_done=False,
            sequence_index=0,
            output_token_ids=[[60, 70, 80]],
            log_probs=[
                [
                    {
                        61: _PropertyLogprobDictRank(logprob=-0.25, rank=1),
                        62: _PropertyLogprobAndRank(logprob=-0.75, rank=2),
                        60: _PropertyRankLogprob(logprob=-3.5, rank=9),
                    },
                    {
                        70: _ClassAttrRankLogprob(logprob=-1.25),
                    },
                    {
                        81: _PropertyLogprobDictRank(logprob=-0.5, rank=1),
                        80: _PropertyLogprobAndRank(logprob=-4.0, rank=None),
                    },
                ]
            ],
            finish_reasons=[ZmqFinishReason.NOT_FINISHED],
            decoding_iter=3,
        ),
    )

    fast_bytes = native.encode_step_fast(
        [rsp],
        frame_seq=240,
        iter_first=3,
        iter_last=3,
        emit_time_ns=600,
        server_message=True,
    )
    assert isinstance(fast_bytes, bytes)

    cpp_bytes = encode_step_responses_bytes(
        [rsp],
        frame_seq=240,
        iter_first=3,
        iter_last=3,
        emit_time_ns=600,
        backend="cpp",
    )
    py_bytes = encode_step_responses_bytes(
        [rsp],
        frame_seq=240,
        iter_first=3,
        iter_last=3,
        emit_time_ns=600,
        backend="python",
    )
    assert fast_bytes == cpp_bytes == py_bytes

    for backend in ("python", "cpp"):
        fseq, decoded, _ = decode_step_server_message_bytes(cpp_bytes, backend=backend)
        assert fseq == 240
        assert len(decoded) == 1
        tok0_lps = require_step_result(decoded[0]).log_probs[0][0]
        assert isinstance(tok0_lps, dict)
        assert set(tok0_lps) == {60, 61, 62}
        assert tok0_lps[61].rank == 1
        assert tok0_lps[62].rank == 2
        assert tok0_lps[60].rank == 9
        assert math.isclose(tok0_lps[61].logprob, -0.25, rel_tol=1e-5)
        assert math.isclose(tok0_lps[62].logprob, -0.75, rel_tol=1e-5)
        assert math.isclose(tok0_lps[60].logprob, -3.5, rel_tol=1e-5)

        tok1_lps = require_step_result(decoded[0]).log_probs[0][1]
        assert isinstance(tok1_lps, dict)
        assert set(tok1_lps) == {70}
        assert tok1_lps[70].rank == 7
        assert math.isclose(tok1_lps[70].logprob, -1.25, rel_tol=1e-5)

        tok2_lps = require_step_result(decoded[0]).log_probs[0][2]
        assert isinstance(tok2_lps, dict)
        assert set(tok2_lps) == {80, 81}
        assert tok2_lps[81].rank == 1
        assert tok2_lps[80].rank is None
        assert math.isclose(tok2_lps[81].logprob, -0.5, rel_tol=1e-5)
        assert math.isclose(tok2_lps[80].logprob, -4.0, rel_tol=1e-5)


def test_step_fast_encode_bails_on_bool_ctx_chunk_stats(native: ModuleType) -> None:
    """Boolean values in ctx chunk stats attributes bail out of encode_step_fast and match Python."""
    import types

    from tensorrt_llm.executor.zmq_wire.codec import (
        ZmqFinishReason,
        ZmqStepResponse,
        ZmqStepResult,
        encode_step_responses_bytes,
    )

    raw_res_bytes = _pack_cpp_result_bytes(output_token_ids=[[19]], finish_reasons=[0])
    py_res = types.SimpleNamespace(_log_probs=None)

    class _FakeSerializedBoolCtxResult:
        def __init__(self, **extra_attrs: object) -> None:
            self._result: bytes | object = raw_res_bytes
            self._py_result: object = py_res
            self.is_final: bool = False
            self.is_request_done: bool = False
            for key, val in extra_attrs.items():
                setattr(self, key, val)

        def deserialize(self) -> None:
            self._result = types.SimpleNamespace(
                is_final=False,
                is_sequence_final=False,
                output_token_ids=[[19]],
                finish_reasons=[0],
                decoding_iter=0,
                avg_decoded_tokens_per_iter=1.0,
                sequence_index=0,
            )

        def __getattr__(self, item: str) -> object:
            res = object.__getattribute__(self, "_result")
            return getattr(res, item)

    bool_cases: list[tuple[int, dict[str, object]]] = [
        (520, {"ctx_num_chunks": False}),
        (521, {"ctx_computed_tokens": False}),
        (522, {"ctx_first_begin": False}),
        (523, {"ctx_num_chunks": True}),
    ]
    for idx, (cid, attrs) in enumerate(bool_cases):
        zmq_rsp = ZmqStepResponse(
            client_id=cid,
            request_id=cid,
            result=ZmqStepResult(
                is_final=False,
                is_request_done=False,
                output_token_ids=[[19]],
                finish_reasons=[ZmqFinishReason.NOT_FINISHED],
                **attrs,
            ),
        )
        assert (
            native.encode_step_fast(
                [zmq_rsp],
                frame_seq=250 + idx,
                iter_first=1,
                iter_last=1,
                emit_time_ns=700,
                server_message=True,
            )
            is None
        )
        assert encode_step_responses_bytes(
            [zmq_rsp],
            frame_seq=250 + idx,
            iter_first=1,
            iter_last=1,
            emit_time_ns=700,
            backend="cpp",
        ) == encode_step_responses_bytes(
            [zmq_rsp],
            frame_seq=250 + idx,
            iter_first=1,
            iter_last=1,
            emit_time_ns=700,
            backend="python",
        )

        def _make_ser_rsp(
            client_id: int = cid, fields: dict[str, object] = attrs
        ) -> types.SimpleNamespace:
            return types.SimpleNamespace(
                client_id=client_id,
                request_id=client_id,
                result=_FakeSerializedBoolCtxResult(**fields),
                error_msg=None,
                has_error=lambda: False,
            )

        assert (
            native.encode_step_fast(
                [_make_ser_rsp()],
                frame_seq=260 + idx,
                iter_first=1,
                iter_last=1,
                emit_time_ns=700,
                server_message=True,
            )
            is None
        )
        assert encode_step_responses_bytes(
            [_make_ser_rsp()],
            frame_seq=260 + idx,
            iter_first=1,
            iter_last=1,
            emit_time_ns=700,
            backend="cpp",
        ) == encode_step_responses_bytes(
            [_make_ser_rsp()],
            frame_seq=260 + idx,
            iter_first=1,
            iter_last=1,
            emit_time_ns=700,
            backend="python",
        )


def test_step_fast_decode_preserves_genuine_leading_nan_vs_disagg_sentinel(
    native: ModuleType,
) -> None:
    """Genuine leading NaN logprob is preserved while disagg omitted-token-0 sentinel is stripped."""
    import types

    from tensorrt_llm.executor.zmq_wire.codec import (
        ZmqFinishReason,
        ZmqLogprob,
        ZmqStepResponse,
        ZmqStepResult,
        decode_step_frame,
        decode_step_server_message_bytes,
        encode_step_responses_bytes,
    )

    # 1. Genuine leading float("nan") on a 2-token row must be preserved (length 2) for both
    #    simple_format=False and simple_format=True across C++ fast decode and Python decode_step_frame.
    genuine_nan_rsp = ZmqStepResponse(
        client_id=411,
        request_id=411,
        result=ZmqStepResult(
            is_final=False,
            is_request_done=False,
            sequence_index=0,
            output_token_ids=[[30, 31]],
            log_probs=[[float("nan"), -0.5]],
            finish_reasons=[ZmqFinishReason.NOT_FINISHED],
            decoding_iter=2,
        ),
    )

    for enc_backend in ("cpp", "python"):
        wire_bytes = encode_step_responses_bytes(
            [genuine_nan_rsp],
            frame_seq=270,
            iter_first=2,
            iter_last=2,
            emit_time_ns=800,
            backend=enc_backend,
        )
        msg = pb.session_pb2.ServerMessage()
        msg.ParseFromString(wire_bytes)
        py_decoded = decode_step_frame(msg)
        assert len(py_decoded) == 1
        py_lps = require_step_result(py_decoded[0]).log_probs[0]
        assert len(py_lps) == 2
        assert isinstance(py_lps[0], float) and math.isnan(py_lps[0])
        assert math.isclose(py_lps[1], -0.5, rel_tol=1e-5)

        for simple_fmt in (False, True):
            results_map = {
                411: types.SimpleNamespace(
                    sampling_params=types.SimpleNamespace(
                        use_beam_search=False, logprobs_simple_format=simple_fmt
                    )
                )
            }
            fast_out = native.decode_step_server_message_fast(
                wire_bytes,
                results_map,
                response_type=ZmqStepResponse,
                result_type=ZmqStepResult,
                finish_reasons=(ZmqFinishReason.NOT_FINISHED,),
                logprob_type=ZmqLogprob,
            )
            assert fast_out is not None
            fseq_fast, dec_fast = fast_out
            assert fseq_fast == 270
            assert len(dec_fast) == 1
            cpp_lps = dec_fast[0].result.log_probs[0]
            assert len(cpp_lps) == 2
            assert isinstance(cpp_lps[0], float) and math.isnan(cpp_lps[0])
            assert math.isclose(cpp_lps[1], -0.5, rel_tol=1e-5)

            fseq_dec, dec_cpp, pre_fin = decode_step_server_message_bytes(
                wire_bytes, results_map=results_map, backend="cpp"
            )
            assert fseq_dec == 270 and pre_fin is True and len(dec_cpp) == 1
            assert len(require_step_result(dec_cpp[0]).log_probs[0]) == 2
            assert math.isnan(require_step_result(dec_cpp[0]).log_probs[0][0])
            assert math.isclose(require_step_result(dec_cpp[0]).log_probs[0][1], -0.5, rel_tol=1e-5)

    # 2. Disaggregated omitted-first-token row (len(lp_seq) == len(tokens) - 1) encoded via
    #    encode_step_responses_bytes still strips the leading sentinel in both C++ and Python.
    disagg_rsp = ZmqStepResponse(
        client_id=412,
        request_id=412,
        result=ZmqStepResult(
            is_final=False,
            is_request_done=False,
            sequence_index=0,
            output_token_ids=[[40, 41]],
            log_probs=[[-0.5]],
            finish_reasons=[ZmqFinishReason.NOT_FINISHED],
            decoding_iter=2,
        ),
    )
    for enc_backend in ("cpp", "python"):
        disagg_wire = encode_step_responses_bytes(
            [disagg_rsp],
            frame_seq=271,
            iter_first=2,
            iter_last=2,
            emit_time_ns=801,
            backend=enc_backend,
        )
        disagg_msg = pb.session_pb2.ServerMessage()
        disagg_msg.ParseFromString(disagg_wire)
        py_disagg = decode_step_frame(disagg_msg)
        assert len(py_disagg) == 1
        assert len(require_step_result(py_disagg[0]).log_probs[0]) == 1
        assert math.isclose(require_step_result(py_disagg[0]).log_probs[0][0], -0.5, rel_tol=1e-5)

        for simple_fmt in (False, True):
            results_map = {
                412: types.SimpleNamespace(
                    sampling_params=types.SimpleNamespace(
                        use_beam_search=False, logprobs_simple_format=simple_fmt
                    )
                )
            }
            fast_disagg = native.decode_step_server_message_fast(
                disagg_wire,
                results_map,
                response_type=ZmqStepResponse,
                result_type=ZmqStepResult,
                finish_reasons=(ZmqFinishReason.NOT_FINISHED,),
                logprob_type=ZmqLogprob,
            )
            assert fast_disagg is not None
            _, dec_disagg = fast_disagg
            assert len(dec_disagg) == 1
            assert len(dec_disagg[0].result.log_probs[0]) == 1
            assert math.isclose(dec_disagg[0].result.log_probs[0][0], -0.5, rel_tol=1e-5)


def test_step_fast_encode_respects_falsy_logprob_storage(native: ModuleType) -> None:
    """Serialized LlmResult with falsy _py_result._log_probs matches Python and omits logprobs."""
    import types

    from tensorrt_llm.executor.zmq_wire.codec import (
        decode_step_server_message_bytes,
        encode_step_responses_bytes,
    )

    raw_res_bytes = _pack_cpp_result_bytes(
        output_token_ids=[[55, 56]],
        finish_reasons=[0],
        decoding_iter=3,
        sequence_index=0,
    )

    class _FalsyLogProbStorage:
        def __init__(self) -> None:
            self.log_probs: list[list[float]] = [[-0.2, -0.3]]
            self.cum_log_probs: list[float] = [-0.5]

        def __bool__(self) -> bool:
            return False

    class _FakePyResult:
        def __init__(self) -> None:
            self._log_probs: _FalsyLogProbStorage = _FalsyLogProbStorage()

        @property
        def log_probs(self) -> list[list[float]] | None:
            if not self._log_probs or not hasattr(self._log_probs, "log_probs"):
                return None
            return self._log_probs.log_probs

        @property
        def cum_log_probs(self) -> list[float] | None:
            if not self._log_probs or not hasattr(self._log_probs, "cum_log_probs"):
                return None
            return self._log_probs.cum_log_probs

    class _FakeSerializedLlmResult:
        def __init__(self) -> None:
            self._result: bytes | object = raw_res_bytes
            self._py_result: _FakePyResult = _FakePyResult()
            self.is_final: bool = False
            self.is_request_done: bool = False
            self.cached_tokens: int = 0

        @property
        def log_probs(self) -> list[list[float]] | None:
            return self._py_result.log_probs

        @property
        def cum_log_probs(self) -> list[float] | None:
            return self._py_result.cum_log_probs

        def deserialize(self) -> None:
            self._result = types.SimpleNamespace(
                is_final=False,
                is_sequence_final=False,
                output_token_ids=[[55, 56]],
                finish_reasons=[0],
                decoding_iter=3,
                avg_decoded_tokens_per_iter=1.0,
                sequence_index=0,
            )

        def __getattr__(self, item: str) -> object:
            res = object.__getattribute__(self, "_result")
            return getattr(res, item)

    def _make_rsp() -> types.SimpleNamespace:
        return types.SimpleNamespace(
            client_id=421,
            request_id=421,
            result=_FakeSerializedLlmResult(),
            error_msg=None,
            has_error=lambda: False,
        )

    fast_bytes = native.encode_step_fast(
        [_make_rsp()],
        frame_seq=280,
        iter_first=3,
        iter_last=3,
        emit_time_ns=900,
        server_message=True,
    )
    assert isinstance(fast_bytes, bytes)

    cpp_bytes = encode_step_responses_bytes(
        [_make_rsp()],
        frame_seq=280,
        iter_first=3,
        iter_last=3,
        emit_time_ns=900,
        backend="cpp",
    )
    py_bytes = encode_step_responses_bytes(
        [_make_rsp()],
        frame_seq=280,
        iter_first=3,
        iter_last=3,
        emit_time_ns=900,
        backend="python",
    )
    assert fast_bytes == cpp_bytes == py_bytes

    fseq, decoded, pre_fin = decode_step_server_message_bytes(cpp_bytes, backend="cpp")
    assert fseq == 280 and pre_fin is True and len(decoded) == 1
    assert require_step_result(decoded[0]).output_token_ids == [[55, 56]]
    assert require_step_result(decoded[0]).log_probs is None
    assert require_step_result(decoded[0]).cum_log_probs is None


def test_step_fast_decode_single_token_disagg_omitted_logprobs_roundtrip(
    native: ModuleType,
) -> None:
    """Single-token disaggregated generation_only row roundtrips to log_probs=[[]] in C++ and Python."""
    import types

    from tensorrt_llm.executor.zmq_wire.codec import (
        ZmqFinishReason,
        ZmqLogprob,
        ZmqStepResponse,
        ZmqStepResult,
        decode_step_frame,
        decode_step_server_message_bytes,
        encode_step_responses_bytes,
    )

    rsp = ZmqStepResponse(
        client_id=431,
        request_id=431,
        result=ZmqStepResult(
            is_final=False,
            is_request_done=False,
            sequence_index=0,
            output_token_ids=[[42]],
            log_probs=[[]],
            finish_reasons=[ZmqFinishReason.NOT_FINISHED],
            decoding_iter=1,
        ),
    )

    for enc_backend in ("cpp", "python"):
        wire_bytes = encode_step_responses_bytes(
            [rsp],
            frame_seq=290,
            iter_first=1,
            iter_last=1,
            emit_time_ns=910,
            backend=enc_backend,
        )
        msg = pb.session_pb2.ServerMessage()
        msg.ParseFromString(wire_bytes)

        # Low-level frame decode preserves ROW_FLAG_HAS_LOGPROBS | ROW_FLAG_OMIT_FIRST_LOGPROB
        # and the single padded NaN in row.lp_sampled across both Python and C++ backends.
        for frame_backend in ("python", "cpp"):
            frame_rows = wc.decode_frame(msg.frame, backend=frame_backend)
            assert len(frame_rows) == 1
            assert (frame_rows[0].row_flags & wc.ROW_FLAG_HAS_LOGPROBS) != 0
            assert (frame_rows[0].row_flags & wc.ROW_FLAG_OMIT_FIRST_LOGPROB) != 0
            assert frame_rows[0].lp_sampled is not None
            assert len(frame_rows[0].lp_sampled) == 1
            assert math.isnan(frame_rows[0].lp_sampled[0])

        py_decoded = decode_step_frame(msg)
        assert len(py_decoded) == 1
        assert require_step_result(py_decoded[0]).output_token_ids == [[42]]
        assert require_step_result(py_decoded[0]).log_probs == [[]]

        for simple_fmt in (False, True):
            results_map = {
                431: types.SimpleNamespace(
                    sampling_params=types.SimpleNamespace(
                        use_beam_search=False, logprobs_simple_format=simple_fmt
                    )
                )
            }
            fast_out = native.decode_step_server_message_fast(
                wire_bytes,
                results_map,
                response_type=ZmqStepResponse,
                result_type=ZmqStepResult,
                finish_reasons=(ZmqFinishReason.NOT_FINISHED,),
                logprob_type=ZmqLogprob,
            )
            assert fast_out is not None
            fseq_fast, dec_fast = fast_out
            assert fseq_fast == 290
            assert len(dec_fast) == 1
            assert dec_fast[0].result.output_token_ids == [[42]]
            assert dec_fast[0].result.log_probs == [[]]

            fseq_dec, dec_cpp, pre_fin = decode_step_server_message_bytes(
                wire_bytes, results_map=results_map, backend="cpp"
            )
            assert fseq_dec == 290 and pre_fin is True and len(dec_cpp) == 1
            assert require_step_result(dec_cpp[0]).log_probs == [[]]


def test_step_fast_decode_simple_logprobs_missing_tok_with_nan_sampled_returns_nan(
    native: ModuleType,
) -> None:
    """In simple_format, tokId absent from topk with NaN lp_sampled decodes to NaN, matching Python."""
    import types

    from tensorrt_llm.executor.zmq_wire.codec import (
        ZmqFinishReason,
        ZmqLogprob,
        ZmqStepResponse,
        ZmqStepResult,
        decode_step_server_message_bytes,
    )
    from tensorrt_llm.executor.zmq_wire.transport import ChannelTag, pack_raw_frame
    from tensorrt_llm.llmapi.engine_client.zmq_wire import proxy_decode_raw_frame

    # Token 0 has a finite sampled logprob (-0.10) so the row is sampledPresent.
    # Token 1 (tokId=52) has lp_sampled=NaN and topk entries that do NOT contain 52.
    row = wc.FrameRow(
        handle=971,
        seq=0,
        tokens=[51, 52],
        lp_sampled=[-0.10, float("nan")],
        lp_topk=[
            [(51, -0.10), (99, -1.20)],
            [(98, -0.25), (97, -1.50)],
        ],
    )
    raw_msg = pb.session_pb2.ServerMessage(
        frame=wc.encode_frame([row], frame_seq=291, backend="python")
    ).SerializeToString()

    results_map = {
        971: types.SimpleNamespace(
            sampling_params=types.SimpleNamespace(
                use_beam_search=False, logprobs_simple_format=True
            )
        )
    }

    fast_out = native.decode_step_server_message_fast(
        raw_msg,
        results_map,
        response_type=ZmqStepResponse,
        result_type=ZmqStepResult,
        finish_reasons=(ZmqFinishReason.NOT_FINISHED,),
        logprob_type=ZmqLogprob,
    )
    assert fast_out is not None
    fseq_fast, dec_fast = fast_out
    assert fseq_fast == 291
    assert len(dec_fast) == 1
    cpp_lps = dec_fast[0].result.log_probs[0]
    assert len(cpp_lps) == 2
    assert math.isclose(cpp_lps[0], -0.10, rel_tol=1e-5)
    assert isinstance(cpp_lps[1], float) and math.isnan(cpp_lps[1])

    hmac_key = b"test-hmac-key"
    signed_frame = pack_raw_frame(ChannelTag.SERVER_MESSAGE, 0, raw_msg, hmac_key)
    dec_py = proxy_decode_raw_frame(
        signed_frame, hmac_key, results_map=types.MappingProxyType(results_map)
    )
    assert dec_py is not None and len(dec_py) == 1
    py_lps = require_step_result(dec_py[0]).log_probs[0]
    assert len(py_lps) == 2
    assert math.isclose(py_lps[0], -0.10, rel_tol=1e-5)
    assert isinstance(py_lps[1], float) and math.isnan(py_lps[1])

    _, dec_cpp_helper, pre_fin = decode_step_server_message_bytes(
        raw_msg, results_map=results_map, backend="cpp"
    )
    assert pre_fin is True and len(dec_cpp_helper) == 1
    helper_lps = require_step_result(dec_cpp_helper[0]).log_probs[0]
    assert len(helper_lps) == 2
    assert math.isclose(helper_lps[0], -0.10, rel_tol=1e-5)
    assert isinstance(helper_lps[1], float) and math.isnan(helper_lps[1])


def test_step_fast_decode_disagg_omitted_first_with_canonical_nan_logprob(
    native: ModuleType,
) -> None:
    """Disaggregated omitted-token-0 sentinel is stripped even when subsequent logprob is NaN."""
    import types

    from tensorrt_llm.executor.zmq_wire.codec import (
        ZmqFinishReason,
        ZmqLogprob,
        ZmqStepResponse,
        ZmqStepResult,
        decode_step_frame,
        decode_step_server_message_bytes,
        encode_step_responses_bytes,
    )
    from tensorrt_llm.executor.zmq_wire.transport import ChannelTag, pack_raw_frame
    from tensorrt_llm.llmapi.engine_client.zmq_wire import proxy_decode_raw_frame

    rsp = ZmqStepResponse(
        client_id=432,
        request_id=432,
        result=ZmqStepResult(
            is_final=False,
            is_request_done=False,
            sequence_index=0,
            output_token_ids=[[10, 20]],
            log_probs=[[float("nan")]],
            finish_reasons=[ZmqFinishReason.NOT_FINISHED],
            decoding_iter=2,
        ),
    )
    hmac_key = b"test-hmac-key"

    for enc_backend in ("cpp", "python"):
        wire_bytes = encode_step_responses_bytes(
            [rsp],
            frame_seq=292,
            iter_first=2,
            iter_last=2,
            emit_time_ns=920,
            backend=enc_backend,
        )
        msg = pb.session_pb2.ServerMessage()
        msg.ParseFromString(wire_bytes)

        # Wire frame sets ROW_FLAG_HAS_LOGPROBS | ROW_FLAG_OMIT_FIRST_LOGPROB and holds two NaNs
        # ([omitted slot 0 padding, genuine NaN for token 1]) across both frame decoders.
        for frame_backend in ("python", "cpp"):
            frame_rows = wc.decode_frame(msg.frame, backend=frame_backend)
            assert len(frame_rows) == 1
            assert (frame_rows[0].row_flags & wc.ROW_FLAG_HAS_LOGPROBS) != 0
            assert (frame_rows[0].row_flags & wc.ROW_FLAG_OMIT_FIRST_LOGPROB) != 0
            assert frame_rows[0].lp_sampled is not None
            assert len(frame_rows[0].lp_sampled) == 2
            assert math.isnan(frame_rows[0].lp_sampled[0])
            assert math.isnan(frame_rows[0].lp_sampled[1])

        py_decoded = decode_step_frame(msg)
        assert len(py_decoded) == 1
        assert require_step_result(py_decoded[0]).output_token_ids == [[10, 20]]
        py_lps = require_step_result(py_decoded[0]).log_probs[0]
        assert len(py_lps) == 1
        assert isinstance(py_lps[0], float) and math.isnan(py_lps[0])

        signed_frame = pack_raw_frame(ChannelTag.SERVER_MESSAGE, 0, wire_bytes, hmac_key)

        for simple_fmt in (False, True):
            results_map = {
                432: types.SimpleNamespace(
                    sampling_params=types.SimpleNamespace(
                        use_beam_search=False, logprobs_simple_format=simple_fmt
                    )
                )
            }
            fast_out = native.decode_step_server_message_fast(
                wire_bytes,
                results_map,
                response_type=ZmqStepResponse,
                result_type=ZmqStepResult,
                finish_reasons=(ZmqFinishReason.NOT_FINISHED,),
                logprob_type=ZmqLogprob,
            )
            assert fast_out is not None
            fseq_fast, dec_fast = fast_out
            assert fseq_fast == 292
            assert len(dec_fast) == 1
            assert dec_fast[0].result.output_token_ids == [[10, 20]]
            cpp_lps = dec_fast[0].result.log_probs[0]
            assert len(cpp_lps) == 1
            assert isinstance(cpp_lps[0], float) and math.isnan(cpp_lps[0])

            fseq_dec, dec_cpp, pre_fin = decode_step_server_message_bytes(
                wire_bytes, results_map=results_map, backend="cpp"
            )
            assert fseq_dec == 292 and pre_fin is True and len(dec_cpp) == 1
            helper_lps = require_step_result(dec_cpp[0]).log_probs[0]
            assert len(helper_lps) == 1
            assert isinstance(helper_lps[0], float) and math.isnan(helper_lps[0])

            dec_py_proxy = proxy_decode_raw_frame(
                signed_frame, hmac_key, results_map=types.MappingProxyType(results_map)
            )
            assert dec_py_proxy is not None and len(dec_py_proxy) == 1
            proxy_lps = require_step_result(dec_py_proxy[0]).log_probs[0]
            assert len(proxy_lps) == 1
            assert isinstance(proxy_lps[0], float) and math.isnan(proxy_lps[0])


def test_step_fast_encode_serialized_result_negative_iter_or_seq_bails(
    native: ModuleType,
) -> None:
    """Serialized C++ result with negative decoding_iter or sequence_index bails to Python."""
    import types

    py_res = types.SimpleNamespace(_log_probs=None)

    def _make_rsp(
        client_id: int, *, decoding_iter: int, sequence_index: int
    ) -> types.SimpleNamespace:
        raw_bytes = _pack_cpp_result_bytes(
            output_token_ids=[[10]],
            finish_reasons=[0],
            decoding_iter=decoding_iter,
            sequence_index=sequence_index,
        )
        return types.SimpleNamespace(
            client_id=client_id,
            request_id=client_id,
            result=types.SimpleNamespace(
                _result=raw_bytes,
                _py_result=py_res,
                is_final=False,
                is_request_done=False,
                cached_tokens=0,
            ),
            error_msg=None,
            has_error=lambda: False,
        )

    assert (
        native.encode_step_fast(
            [_make_rsp(440, decoding_iter=0, sequence_index=0)],
            frame_seq=293,
            iter_first=0,
            iter_last=0,
            emit_time_ns=930,
            server_message=True,
        )
        is not None
    )
    assert (
        native.encode_step_fast(
            [_make_rsp(441, decoding_iter=-1, sequence_index=0)],
            frame_seq=294,
            iter_first=0,
            iter_last=0,
            emit_time_ns=930,
            server_message=True,
        )
        is None
    )
    assert (
        native.encode_step_fast(
            [_make_rsp(442, decoding_iter=0, sequence_index=-1)],
            frame_seq=295,
            iter_first=0,
            iter_last=0,
            emit_time_ns=930,
            server_message=True,
        )
        is None
    )


def test_step_fast_decode_unranked_single_entry_logprob_preserves_none_rank(
    native: ModuleType,
) -> None:
    """Single-entry generation logprob dict with rank=None roundtrips identically in C++ and Python."""
    from tensorrt_llm.executor.zmq_wire.codec import (
        ZmqFinishReason,
        ZmqLogprob,
        ZmqStepResponse,
        ZmqStepResult,
        decode_step_frame,
        decode_step_server_message_bytes,
        encode_step_responses_bytes,
    )

    rsp = ZmqStepResponse(
        client_id=450,
        request_id=450,
        result=ZmqStepResult(
            is_final=False,
            is_request_done=False,
            sequence_index=0,
            output_token_ids=[[42]],
            log_probs=[[{42: ZmqLogprob(logprob=-0.5, rank=None)}]],
            finish_reasons=[ZmqFinishReason.NOT_FINISHED],
            decoding_iter=1,
        ),
    )

    cpp_bytes = encode_step_responses_bytes(
        [rsp],
        frame_seq=296,
        iter_first=1,
        iter_last=1,
        emit_time_ns=940,
        backend="cpp",
    )
    py_bytes = encode_step_responses_bytes(
        [rsp],
        frame_seq=296,
        iter_first=1,
        iter_last=1,
        emit_time_ns=940,
        backend="python",
    )
    assert cpp_bytes == py_bytes

    msg = pb.session_pb2.ServerMessage()
    msg.ParseFromString(cpp_bytes)
    py_decoded = decode_step_frame(msg)
    assert len(py_decoded) == 1
    py_lp_dict = require_step_result(py_decoded[0]).log_probs[0][0]
    assert isinstance(py_lp_dict, dict)
    assert set(py_lp_dict.keys()) == {42}
    assert math.isclose(py_lp_dict[42].logprob, -0.5, rel_tol=1e-5)
    assert py_lp_dict[42].rank is None

    fast_out = native.decode_step_server_message_fast(
        cpp_bytes,
        None,
        response_type=ZmqStepResponse,
        result_type=ZmqStepResult,
        finish_reasons=(ZmqFinishReason.NOT_FINISHED,),
        logprob_type=ZmqLogprob,
    )
    assert fast_out is not None
    fseq_fast, dec_fast = fast_out
    assert fseq_fast == 296
    assert len(dec_fast) == 1
    cpp_lp_dict = dec_fast[0].result.log_probs[0][0]
    assert isinstance(cpp_lp_dict, dict)
    assert set(cpp_lp_dict.keys()) == {42}
    assert math.isclose(cpp_lp_dict[42].logprob, -0.5, rel_tol=1e-5)
    assert cpp_lp_dict[42].rank is None

    fseq_dec, dec_cpp, pre_fin = decode_step_server_message_bytes(cpp_bytes, backend="cpp")
    assert fseq_dec == 296 and pre_fin is True and len(dec_cpp) == 1
    helper_lp_dict = require_step_result(dec_cpp[0]).log_probs[0][0]
    assert isinstance(helper_lp_dict, dict)
    assert set(helper_lp_dict.keys()) == {42}
    assert math.isclose(helper_lp_dict[42].logprob, -0.5, rel_tol=1e-5)
    assert helper_lp_dict[42].rank is None


def test_step_fast_decode_simple_logprobs_duplicate_tok_id_last_wins(
    native: ModuleType,
) -> None:
    """Duplicate tokId entries in lp_topk use last-write-wins under simple_format in C++ and Python."""
    import types

    from tensorrt_llm.executor.zmq_wire.codec import (
        ZmqFinishReason,
        ZmqLogprob,
        ZmqStepResponse,
        ZmqStepResult,
        decode_step_server_message_bytes,
    )
    from tensorrt_llm.executor.zmq_wire.transport import ChannelTag, pack_raw_frame
    from tensorrt_llm.llmapi.engine_client.zmq_wire import proxy_decode_raw_frame

    row = wc.FrameRow(
        handle=972,
        seq=0,
        tokens=[42],
        lp_sampled=[-0.10],
        lp_topk=[[(42, -0.25), (99, -1.50), (42, -0.75)]],
    )
    raw_msg = pb.session_pb2.ServerMessage(
        frame=wc.encode_frame([row], frame_seq=297, backend="python")
    ).SerializeToString()

    results_map = {
        972: types.SimpleNamespace(
            sampling_params=types.SimpleNamespace(
                use_beam_search=False, logprobs_simple_format=True
            )
        )
    }

    fast_out = native.decode_step_server_message_fast(
        raw_msg,
        results_map,
        response_type=ZmqStepResponse,
        result_type=ZmqStepResult,
        finish_reasons=(ZmqFinishReason.NOT_FINISHED,),
        logprob_type=ZmqLogprob,
    )
    assert fast_out is not None
    fseq_fast, dec_fast = fast_out
    assert fseq_fast == 297
    assert len(dec_fast) == 1
    cpp_lps = dec_fast[0].result.log_probs[0]
    assert len(cpp_lps) == 1
    assert math.isclose(cpp_lps[0], -0.75, rel_tol=1e-5)

    hmac_key = b"test-hmac-key"
    signed_frame = pack_raw_frame(ChannelTag.SERVER_MESSAGE, 0, raw_msg, hmac_key)
    dec_py = proxy_decode_raw_frame(
        signed_frame, hmac_key, results_map=types.MappingProxyType(results_map)
    )
    assert dec_py is not None and len(dec_py) == 1
    py_lps = require_step_result(dec_py[0]).log_probs[0]
    assert len(py_lps) == 1
    assert math.isclose(py_lps[0], -0.75, rel_tol=1e-5)
    assert math.isclose(cpp_lps[0], py_lps[0], rel_tol=1e-5)

    fseq_helper, dec_cpp_helper, pre_fin = decode_step_server_message_bytes(
        raw_msg, results_map=results_map, backend="cpp"
    )
    assert fseq_helper == 297 and pre_fin is True and len(dec_cpp_helper) == 1
    assert math.isclose(require_step_result(dec_cpp_helper[0]).log_probs[0][0], -0.75, rel_tol=1e-5)


def test_step_fast_encode_checks_has_error_before_error_msg_on_slotted_response(
    native: ModuleType,
) -> None:
    """Slotted response whose error_msg raises RuntimeError when has_error() is False encodes cleanly."""
    from tensorrt_llm.executor.zmq_wire.codec import (
        ZmqFinishReason,
        ZmqStepResult,
        decode_step_server_message_bytes,
    )

    class _CppLikeResponse:
        __slots__ = ("client_id", "request_id", "result", "_has_err")

        def __init__(self, cid: int, res: object, *, has_err: bool = False) -> None:
            self.client_id = cid
            self.request_id = cid
            self.result = res
            self._has_err = has_err

        def has_error(self) -> bool:
            return self._has_err

        @property
        def error_msg(self) -> str:
            if not self._has_err:
                raise RuntimeError("Cannot get error_msg when has_error() is False")
            return "boom"

    ok_rsp = _CppLikeResponse(
        980,
        ZmqStepResult(
            is_final=False,
            is_request_done=False,
            sequence_index=0,
            output_token_ids=[[55]],
            finish_reasons=[ZmqFinishReason.NOT_FINISHED],
            decoding_iter=1,
        ),
        has_err=False,
    )
    fast_bytes = native.encode_step_fast(
        [ok_rsp],
        frame_seq=298,
        iter_first=1,
        iter_last=1,
        emit_time_ns=950,
        server_message=True,
    )
    assert fast_bytes is not None
    fseq, dec, _ = decode_step_server_message_bytes(fast_bytes, backend="cpp")
    assert fseq == 298 and len(dec) == 1
    assert dec[0].client_id == 980
    assert require_step_result(dec[0]).output_token_ids == [[55]]

    # When has_error() is True, encode_step_fast bails out without calling error_msg.
    err_rsp = _CppLikeResponse(981, None, has_err=True)
    assert (
        native.encode_step_fast(
            [err_rsp],
            frame_seq=299,
            iter_first=1,
            iter_last=1,
            emit_time_ns=951,
            server_message=True,
        )
        is None
    )


def test_row_flag_has_logprobs_three_row_roundtrip_parity(native: ModuleType) -> None:
    """3-row frame (all-NaN ranked + no-logprobs + disagg omit-first) matches in Python & C++."""
    import types

    from tensorrt_llm.executor.zmq_wire.codec import (
        ZmqFinishReason,
        ZmqLogprob,
        ZmqStepResponse,
        ZmqStepResult,
        decode_step_frame,
        decode_step_server_message_bytes,
    )

    # Row 0: genuine all-NaN logprob with rank=1 (ROW_FLAG_HAS_LOGPROBS set).
    row_all_nan = wc.FrameRow(
        handle=1001,
        seq=0,
        tokens=[11],
        row_flags=wc.ROW_FLAG_HAS_LOGPROBS,
        lp_sampled=[float("nan")],
        lp_rank=[1],
        avg_decoded_tokens_per_iter=1.25,
    )
    # Row 1: no logprobs on this row (ROW_FLAG_HAS_LOGPROBS unset).
    row_no_lp = wc.FrameRow(
        handle=1002,
        seq=0,
        tokens=[22],
        row_flags=wc.ROW_FLAG_NONE,
        lp_sampled=None,
        avg_decoded_tokens_per_iter=None,
    )
    # Row 2: disaggregated omitted-first-token row (HAS_LOGPROBS | OMIT_FIRST_LOGPROB).
    row_disagg_omit = wc.FrameRow(
        handle=1003,
        seq=0,
        tokens=[33, 34],
        row_flags=wc.ROW_FLAG_HAS_LOGPROBS | wc.ROW_FLAG_OMIT_FIRST_LOGPROB,
        lp_sampled=[float("nan"), -0.75],
        lp_rank=[0, 2],
        avg_decoded_tokens_per_iter=2.5,
    )

    rows_in = [row_all_nan, row_no_lp, row_disagg_omit]
    for enc_backend in ("python", "cpp"):
        wire_bytes = wc.encode_frame_bytes(
            rows_in,
            frame_seq=310,
            iter_first=3,
            iter_last=3,
            emit_time_ns=1234,
            server_message=True,
            backend=enc_backend,
        )
        msg = pb.session_pb2.ServerMessage()
        msg.ParseFromString(wire_bytes)

        # Low-level decode_frame parity (Python vs C++).
        for dec_backend in ("python", "cpp"):
            dec_rows = wc.decode_frame(msg.frame, backend=dec_backend)
            assert len(dec_rows) == 3
            assert (dec_rows[0].row_flags & wc.ROW_FLAG_HAS_LOGPROBS) != 0
            assert dec_rows[0].lp_sampled is not None and len(dec_rows[0].lp_sampled) == 1
            assert math.isnan(dec_rows[0].lp_sampled[0])
            assert dec_rows[0].lp_rank == [1]
            assert dec_rows[0].avg_decoded_tokens_per_iter == pytest.approx(1.25)

            assert (dec_rows[1].row_flags & wc.ROW_FLAG_HAS_LOGPROBS) == 0
            assert dec_rows[1].lp_sampled is None
            assert dec_rows[1].avg_decoded_tokens_per_iter is None

            assert (dec_rows[2].row_flags & wc.ROW_FLAG_HAS_LOGPROBS) != 0
            assert (dec_rows[2].row_flags & wc.ROW_FLAG_OMIT_FIRST_LOGPROB) != 0
            assert dec_rows[2].lp_sampled is not None and len(dec_rows[2].lp_sampled) == 2
            assert math.isnan(dec_rows[2].lp_sampled[0])
            assert dec_rows[2].lp_sampled[1] == pytest.approx(-0.75)
            assert dec_rows[2].lp_rank == [0, 2]
            assert dec_rows[2].avg_decoded_tokens_per_iter == pytest.approx(2.5)

        # High-level Python decode vs C++ fast decode parity.
        py_rsps = decode_step_frame(msg)
        results_map = {
            cid: types.SimpleNamespace(
                sampling_params=types.SimpleNamespace(
                    use_beam_search=False, logprobs_simple_format=False
                )
            )
            for cid in (1001, 1002, 1003)
        }
        fast_out = native.decode_step_server_message_fast(
            wire_bytes,
            results_map,
            response_type=ZmqStepResponse,
            result_type=ZmqStepResult,
            finish_reasons=(ZmqFinishReason.NOT_FINISHED,),
            logprob_type=ZmqLogprob,
        )
        assert fast_out is not None
        fseq_fast, cpp_rsps = fast_out
        assert fseq_fast == 310
        assert len(py_rsps) == len(cpp_rsps) == 3

        for rsps in (py_rsps, cpp_rsps):
            # Row 0: preserved dict {11: Logprob(nan, rank=1)}
            r0 = rsps[0].result
            assert r0.log_probs is not None and len(r0.log_probs) == 1
            assert len(r0.log_probs[0]) == 1
            d0 = r0.log_probs[0][0]
            assert isinstance(d0, dict) and list(d0.keys()) == [11]
            assert math.isnan(d0[11].logprob) and d0[11].rank == 1
            assert r0.avg_decoded_tokens_per_iter == pytest.approx(1.25)

            # Row 1: log_probs is None
            r1 = rsps[1].result
            assert r1.log_probs is None
            assert r1.avg_decoded_tokens_per_iter is None

            # Row 2: omitted slot 0 stripped -> 1 entry for token 34
            r2 = rsps[2].result
            assert r2.log_probs is not None and len(r2.log_probs) == 1
            assert len(r2.log_probs[0]) == 1
            d2 = r2.log_probs[0][0]
            assert isinstance(d2, dict) and list(d2.keys()) == [34]
            assert d2[34].logprob == pytest.approx(-0.75) and d2[34].rank == 2
            assert r2.avg_decoded_tokens_per_iter == pytest.approx(2.5)

        fseq_h, dec_h, pre_fin = decode_step_server_message_bytes(
            wire_bytes, results_map=results_map, backend="cpp"
        )
        assert fseq_h == 310 and pre_fin is True and len(dec_h) == 3
        assert require_step_result(dec_h[1]).log_probs is None


def test_step_fast_decode_out_of_topk_sampled_token_is_first_dict_key(
    native: ModuleType,
) -> None:
    """C++ decode_step_server_message_fast inserts out-of-top-k sampled token first in dict."""
    import types

    from tensorrt_llm.executor.zmq_wire.codec import (
        ZmqFinishReason,
        ZmqLogprob,
        ZmqStepResponse,
        ZmqStepResult,
        decode_step_frame,
    )

    # Sampled token 500 is NOT in top-2 candidates (10, 20); rank=9.
    row = wc.FrameRow(
        handle=1010,
        seq=0,
        tokens=[500],
        row_flags=wc.ROW_FLAG_HAS_LOGPROBS,
        lp_sampled=[-4.25],
        lp_rank=[9],
        lp_topk=[[(10, -0.1), (20, -0.5)]],
    )
    wire_bytes = wc.encode_frame_bytes(
        [row], frame_seq=311, iter_first=1, iter_last=1, server_message=True, backend="python"
    )
    msg = pb.session_pb2.ServerMessage()
    msg.ParseFromString(wire_bytes)

    py_rsps = decode_step_frame(msg)
    py_dict = require_step_result(py_rsps[0]).log_probs[0][0]
    assert isinstance(py_dict, dict)
    assert list(py_dict.keys()) == [500, 10, 20]
    assert py_dict[500].logprob == pytest.approx(-4.25) and py_dict[500].rank == 9

    results_map = {
        1010: types.SimpleNamespace(
            sampling_params=types.SimpleNamespace(
                use_beam_search=False, logprobs_simple_format=False
            )
        )
    }
    fast_out = native.decode_step_server_message_fast(
        wire_bytes,
        results_map,
        response_type=ZmqStepResponse,
        result_type=ZmqStepResult,
        finish_reasons=(ZmqFinishReason.NOT_FINISHED,),
        logprob_type=ZmqLogprob,
    )
    assert fast_out is not None
    _fseq, cpp_rsps = fast_out
    cpp_dict = cpp_rsps[0].result.log_probs[0][0]
    assert list(cpp_dict.keys()) == [500, 10, 20]
    assert cpp_dict[500].logprob == pytest.approx(-4.25) and cpp_dict[500].rank == 9
    assert cpp_dict[10].rank == 1 and cpp_dict[20].rank == 2


def test_step_fast_decode_bails_on_piggybacked_acks_stats_or_lora(
    native: ModuleType,
) -> None:
    """decode_step_server_message_fast returns None when frame has acks, iteration_stats, or lora."""
    from tensorrt_llm.executor.zmq_wire.codec import (
        ZmqFinishReason,
        ZmqLogprob,
        ZmqStepResponse,
        ZmqStepResult,
    )

    sample_row = wc.FrameRow(handle=1020, seq=0, tokens=[7])
    ack = pb.common_pb2.SubmitAck(batch_seq=1)
    iter_stat = pb.stats_pb2.IterationStats(iter=1)
    lora_delta = pb.common_pb2.LoraSetChanged()

    cases: list[tuple[list[wc.FrameRow], dict[str, object]]] = [
        # Non-empty frame with each piggybacked field.
        ([sample_row], {"acks": [ack]}),
        ([sample_row], {"iteration_stats": [iter_stat]}),
        ([sample_row], {"lora_set_changed": [lora_delta]}),
        # Empty frame (n_rows=0) carrying piggybacked metadata must also bail out!
        ([], {"acks": [ack]}),
        ([], {"iteration_stats": [iter_stat]}),
        ([], {"lora_set_changed": [lora_delta]}),
    ]
    for idx, (rows, extra_kw) in enumerate(cases, start=320):
        wire_bytes = wc.encode_frame_bytes(
            rows,
            frame_seq=idx,
            iter_first=1,
            iter_last=1,
            server_message=True,
            backend="python",
            **extra_kw,
        )
        fast_out = native.decode_step_server_message_fast(
            wire_bytes,
            None,
            response_type=ZmqStepResponse,
            result_type=ZmqStepResult,
            finish_reasons=(ZmqFinishReason.NOT_FINISHED,),
            logprob_type=ZmqLogprob,
        )
        assert fast_out is None, f"Expected None fallback for case {extra_kw} (n_rows={len(rows)})"


def test_decode_frame_rejects_duplicate_and_unreferenced_extra_index(
    native: ModuleType,
) -> None:
    """Both Python and C++ frame decoders reject duplicate or unreferenced extra_index entries."""
    del native  # fixture ensures native module is importable

    # 1. Duplicate extra_index: two rows both point to extras[0] (num_extras == 1).
    frame_dup = pb.output_pb2.Frame(
        frame_seq=330,
        n_rows=2,
        handle=struct.pack("<2Q", 1, 2),
        token_offsets=struct.pack("<3I", 0, 1, 2),
        tokens=struct.pack("<2i", 10, 20),
        finish=struct.pack("<2B", 0, 0),
        row_flags=struct.pack("<2H", wc.ROW_FLAG_HAS_EXTRA, wc.ROW_FLAG_HAS_EXTRA),
        extra_index=struct.pack("<2I", 0, 0),
        extras=[pb.output_pb2.RowExtra()],
    )
    raw_dup = frame_dup.SerializeToString()
    for backend in ("python", "cpp"):
        with pytest.raises(ValueError):
            wc.decode_frame_bytes(raw_dup, backend=backend)

    # 2. Unreferenced extra: 1 row references extras[0], but extras has 2 entries.
    frame_unref = pb.output_pb2.Frame(
        frame_seq=331,
        n_rows=1,
        handle=struct.pack("<1Q", 1),
        token_offsets=struct.pack("<2I", 0, 1),
        tokens=struct.pack("<1i", 10),
        finish=struct.pack("<1B", 0),
        row_flags=struct.pack("<1H", wc.ROW_FLAG_HAS_EXTRA),
        extra_index=struct.pack("<1I", 0),
        extras=[pb.output_pb2.RowExtra(), pb.output_pb2.RowExtra()],
    )
    raw_unref = frame_unref.SerializeToString()
    for backend in ("python", "cpp"):
        with pytest.raises(ValueError):
            wc.decode_frame_bytes(raw_unref, backend=backend)

    # 3. Unreferenced extra with no ROW_FLAG_HAS_EXTRA rows at all.
    frame_orphan = pb.output_pb2.Frame(
        frame_seq=332,
        n_rows=1,
        handle=struct.pack("<1Q", 1),
        token_offsets=struct.pack("<2I", 0, 1),
        tokens=struct.pack("<1i", 10),
        finish=struct.pack("<1B", 0),
        row_flags=struct.pack("<1H", 0),
        extras=[pb.output_pb2.RowExtra()],
    )
    raw_orphan = frame_orphan.SerializeToString()
    for backend in ("python", "cpp"):
        with pytest.raises(ValueError):
            wc.decode_frame_bytes(raw_orphan, backend=backend)

    # 4. Unreferenced extra on an empty frame (n_rows == 0).
    frame_empty_orphan = pb.output_pb2.Frame(
        frame_seq=333,
        n_rows=0,
        extras=[pb.output_pb2.RowExtra()],
    )
    raw_empty_orphan = frame_empty_orphan.SerializeToString()
    for backend in ("python", "cpp"):
        with pytest.raises(ValueError):
            wc.decode_frame_bytes(raw_empty_orphan, backend=backend)


def test_encode_step_responses_suppress_ctx_chunks_capability_and_type_error(
    native: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Capability probe skips legacy native modules and propagates runtime TypeErrors."""
    import types

    from tensorrt_llm.executor.zmq_wire import codec

    rsp = codec.ZmqStepResponse(
        client_id=1030,
        request_id=1030,
        result=codec.ZmqStepResult(
            is_final=False,
            is_request_done=False,
            output_token_ids=[[42]],
            finish_reasons=[codec.ZmqFinishReason.NOT_FINISHED],
            ctx_computed_tokens=64,
            ctx_first_begin=0,
            ctx_num_chunks=1,
        ),
    )
    expected_py = codec.encode_step_responses_bytes(
        [rsp],
        frame_seq=340,
        iter_first=1,
        iter_last=1,
        emit_time_ns=1234,
        suppress_ctx_chunks_cids={1030},
        backend="python",
    )

    # 1. Mock native module whose encode_step_fast lacks suppress_ctx_chunks_cids:
    #    must not be invoked with an unsupported kwarg and must fall back cleanly to Python.
    legacy_calls: list[object] = []

    def _legacy_encode_step_fast(
        responses: object,
        *,
        frame_seq: int,
        iter_first: int = 0,
        iter_last: int = 0,
        emit_time_ns: int = 0,
        server_message: bool = True,
    ) -> bytes | None:
        legacy_calls.append(
            (responses, frame_seq, iter_first, iter_last, emit_time_ns, server_message)
        )
        return b"should-not-be-called"

    legacy_native = types.SimpleNamespace(
        encode_step_fast=_legacy_encode_step_fast,
        encode_frame=native.encode_frame,
    )
    monkeypatch.setattr(_native, "resolve", lambda backend=None: legacy_native)

    got_bytes = codec.encode_step_responses_bytes(
        [rsp],
        frame_seq=340,
        iter_first=1,
        iter_last=1,
        emit_time_ns=1234,
        suppress_ctx_chunks_cids={1030},
        backend="cpp",
    )
    assert legacy_calls == []
    assert got_bytes == expected_py

    # 2. Native module supporting suppress_ctx_chunks_cids (both via signature and via flag)
    #    must propagate a runtime TypeError raised inside encode_step_fast rather than swallowing it.
    def _raising_encode_step_fast(
        responses: object,
        *,
        frame_seq: int,
        iter_first: int = 0,
        iter_last: int = 0,
        emit_time_ns: int = 0,
        server_message: bool = True,
        suppress_ctx_chunks_cids: object = None,
    ) -> bytes | None:
        del responses, frame_seq, iter_first, iter_last, emit_time_ns, server_message
        del suppress_ctx_chunks_cids
        raise TypeError("internal runtime type error")

    sig_native = types.SimpleNamespace(encode_step_fast=_raising_encode_step_fast)
    monkeypatch.setattr(_native, "resolve", lambda backend=None: sig_native)
    with pytest.raises(TypeError, match="internal runtime type error"):
        codec.encode_step_responses_bytes(
            [rsp],
            frame_seq=340,
            iter_first=1,
            iter_last=1,
            emit_time_ns=1234,
            suppress_ctx_chunks_cids={1030},
            backend="cpp",
        )

    flagged_native = types.SimpleNamespace(
        SUPPORTS_SUPPRESS_CTX_CHUNKS=True,
        encode_step_fast=_raising_encode_step_fast,
    )
    monkeypatch.setattr(_native, "resolve", lambda backend=None: flagged_native)
    with pytest.raises(TypeError, match="internal runtime type error"):
        codec.encode_step_responses_bytes(
            [rsp],
            frame_seq=340,
            iter_first=1,
            iter_last=1,
            emit_time_ns=1234,
            suppress_ctx_chunks_cids={1030},
            backend="cpp",
        )


def test_step_fast_encode_nan_target_logprob_parity(native: ModuleType) -> None:
    """Target token present with NaN logprob keeps its identity in both Python and C++ encoders."""
    from tensorrt_llm.executor.zmq_wire.codec import (
        ZmqFinishReason,
        ZmqLogprob,
        ZmqStepResponse,
        ZmqStepResult,
        _split_logprob_entry,
        decode_step_server_message_bytes,
        encode_step_responses_bytes,
    )

    assert getattr(native, "SUPPORTS_SUPPRESS_CTX_CHUNKS", False) is True

    # Direct unit test of _split_logprob_entry: target_tid=10 is present with NaN logprob.
    entry = {10: ZmqLogprob(logprob=float("nan"), rank=1), 20: ZmqLogprob(logprob=-0.5, rank=2)}
    resolved_tid, chosen_lp, chosen_rank, cands = _split_logprob_entry(entry, 10)
    assert resolved_tid == 10
    assert math.isnan(chosen_lp)
    assert chosen_rank == 1
    assert len(cands) == 2
    assert cands[0][0] == 10 and math.isnan(cands[0][1])
    assert cands[1][0] == 20 and math.isclose(cands[1][1], -0.5, rel_tol=1e-5)

    # Full encode/decode parity between Python and C++ fast path.
    rsp = ZmqStepResponse(
        client_id=1031,
        request_id=1031,
        result=ZmqStepResult(
            is_final=False,
            is_request_done=False,
            output_token_ids=[[10]],
            log_probs=[[entry]],
            finish_reasons=[ZmqFinishReason.NOT_FINISHED],
            decoding_iter=1,
        ),
    )
    py_bytes = encode_step_responses_bytes(
        [rsp], frame_seq=341, iter_first=1, iter_last=1, emit_time_ns=2000, backend="python"
    )
    cpp_bytes = encode_step_responses_bytes(
        [rsp], frame_seq=341, iter_first=1, iter_last=1, emit_time_ns=2000, backend="cpp"
    )
    assert cpp_bytes == py_bytes

    for backend in ("python", "cpp"):
        fseq, decoded, _ = decode_step_server_message_bytes(cpp_bytes, backend=backend)
        assert fseq == 341
        lp_dict = require_step_result(decoded[0]).log_probs[0][0]
        assert isinstance(lp_dict, dict)
        assert list(lp_dict.keys()) == [10, 20]
        assert math.isnan(lp_dict[10].logprob)
        assert lp_dict[10].rank == 1
        assert math.isclose(lp_dict[20].logprob, -0.5, rel_tol=1e-5)
        assert lp_dict[20].rank == 2


def test_streaming_beam_tensor_range_starts_at_replace_from() -> None:
    """Streaming beam rows anchor output-aligned tensor ranges at row_replace_from, not prior_cnt."""
    from tensorrt_llm.executor.zmq_wire.codec import (
        RawTensor,
        ZmqFinishReason,
        ZmqStepResponse,
        ZmqStepResult,
        decode_step_frame,
        encode_step_responses,
    )

    gen_logits = RawTensor(
        dtype=pb.common_pb2.DTYPE_F32,
        shape=(3, 2),
        data=struct.pack("<6f", 0.1, 0.2, 0.3, 0.4, 0.5, 0.6),
    )
    extra_gen = RawTensor(
        dtype=pb.common_pb2.DTYPE_F32,
        shape=(3, 1),
        data=struct.pack("<3f", 1.0, 2.0, 3.0),
    )

    # Case 1: beam_cids with default replace_from -> row_replace_from=0, prior_cnt=2, len(toks)=3
    #         -> token_range must be [0, 3), not [2, 5).
    beam_rsp = ZmqStepResponse(
        client_id=1032,
        request_id=1032,
        result=ZmqStepResult(
            is_final=False,
            is_request_done=False,
            output_token_ids=[[11, 12, 13]],
            finish_reasons=[ZmqFinishReason.NOT_FINISHED],
            generation_logits=gen_logits,
            additional_generation_outputs={"aux": extra_gen},
        ),
    )
    msg = encode_step_responses(
        [beam_rsp],
        frame_seq=342,
        beam_cids={1032},
        streaming_cids={1032},
        prior_token_counts={(1032, 0): 2},
    )
    decoded = decode_step_frame(msg)
    assert len(decoded) == 1
    ranges_by_kind = {
        (kind, name): trange for kind, name, trange, _ in decoded[0].result.streaming_tensor_ranges
    }
    assert ranges_by_kind[(pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS, "")] == (0, 3)
    assert ranges_by_kind[(pb.output_pb2.OUTPUT_TENSOR_KIND_ADDITIONAL_GENERATION, "aux")] == (0, 3)

    # Case 2: explicit non-zero replace_from=1 with prior_cnt=4, len(toks)=3 -> [1, 4).
    beam_rsp_offset = ZmqStepResponse(
        client_id=1033,
        request_id=1033,
        result=ZmqStepResult(
            is_final=False,
            is_request_done=False,
            output_token_ids=[[21, 22, 23]],
            finish_reasons=[ZmqFinishReason.NOT_FINISHED],
            replace_from=1,
            generation_logits=gen_logits,
            additional_generation_outputs={"aux": extra_gen},
        ),
    )
    msg_offset = encode_step_responses(
        [beam_rsp_offset],
        frame_seq=343,
        beam_cids={1033},
        streaming_cids={1033},
        prior_token_counts={(1033, 0): 4},
    )
    decoded_offset = decode_step_frame(msg_offset)
    assert len(decoded_offset) == 1
    ranges_offset = {
        (kind, name): trange
        for kind, name, trange, _ in decoded_offset[0].result.streaming_tensor_ranges
    }
    assert ranges_offset[(pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS, "")] == (1, 4)
    assert ranges_offset[(pb.output_pb2.OUTPUT_TENSOR_KIND_ADDITIONAL_GENERATION, "aux")] == (1, 4)

    # Case 3: non-beam append-only streaming row keeps seg_begin = prior_cnt ([2, 5)).
    append_rsp = ZmqStepResponse(
        client_id=1034,
        request_id=1034,
        result=ZmqStepResult(
            is_final=False,
            is_request_done=False,
            output_token_ids=[[31, 32, 33]],
            finish_reasons=[ZmqFinishReason.NOT_FINISHED],
            generation_logits=gen_logits,
        ),
    )
    msg_append = encode_step_responses(
        [append_rsp],
        frame_seq=344,
        streaming_cids={1034},
        prior_token_counts={(1034, 0): 2},
    )
    decoded_append = decode_step_frame(msg_append)
    assert len(decoded_append) == 1
    ranges_append = {
        (kind, name): trange
        for kind, name, trange, _ in decoded_append[0].result.streaming_tensor_ranges
    }
    assert ranges_append[(pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS, "")] == (2, 5)


def test_step_fast_encode_decode_preserves_genuine_nan_cum_logprob(native: ModuleType) -> None:
    """Genuine NaN cum_logprob is preserved vs absent cum_logprob in C++ fast path and Python."""
    from tensorrt_llm.executor.zmq_wire.codec import (
        ZmqFinishReason,
        ZmqLogprob,
        ZmqStepResponse,
        ZmqStepResult,
        decode_step_server_message_bytes,
        encode_step_responses_bytes,
    )

    rsps = [
        ZmqStepResponse(
            client_id=1040,
            request_id=1040,
            result=ZmqStepResult(
                is_final=False,
                is_request_done=False,
                sequence_index=0,
                output_token_ids=[[11]],
                cum_log_probs=[float("nan")],
                finish_reasons=[ZmqFinishReason.NOT_FINISHED],
                decoding_iter=1,
            ),
        ),
        ZmqStepResponse(
            client_id=1041,
            request_id=1041,
            result=ZmqStepResult(
                is_final=False,
                is_request_done=False,
                sequence_index=0,
                output_token_ids=[[22]],
                cum_log_probs=None,
                finish_reasons=[ZmqFinishReason.NOT_FINISHED],
                decoding_iter=1,
            ),
        ),
        ZmqStepResponse(
            client_id=1042,
            request_id=1042,
            result=ZmqStepResult(
                is_final=False,
                is_request_done=False,
                sequence_index=0,
                output_token_ids=[[33]],
                cum_log_probs=[-1.75],
                finish_reasons=[ZmqFinishReason.NOT_FINISHED],
                decoding_iter=1,
            ),
        ),
    ]

    fast_bytes = native.encode_step_fast(
        rsps,
        frame_seq=350,
        iter_first=1,
        iter_last=1,
        emit_time_ns=5000,
        server_message=True,
    )
    assert isinstance(fast_bytes, bytes)

    cpp_bytes = encode_step_responses_bytes(
        rsps, frame_seq=350, iter_first=1, iter_last=1, emit_time_ns=5000, backend="cpp"
    )
    py_bytes = encode_step_responses_bytes(
        rsps, frame_seq=350, iter_first=1, iter_last=1, emit_time_ns=5000, backend="python"
    )
    assert fast_bytes == cpp_bytes == py_bytes

    fast_decoded = native.decode_step_server_message_fast(
        cpp_bytes,
        None,
        response_type=ZmqStepResponse,
        result_type=ZmqStepResult,
        finish_reasons=(ZmqFinishReason.NOT_FINISHED,),
        logprob_type=ZmqLogprob,
    )
    assert fast_decoded is not None
    fseq_fast, dec_fast = fast_decoded
    assert fseq_fast == 350 and len(dec_fast) == 3

    for backend, expected_pre_fin in (("cpp", True), ("python", False)):
        fseq, dec, pre_fin = decode_step_server_message_bytes(cpp_bytes, backend=backend)
        assert fseq == 350
        assert pre_fin is expected_pre_fin
        assert len(dec) == 3

        assert require_step_result(dec[0]).cum_log_probs is not None
        assert len(dec[0].result.cum_log_probs) == 1
        assert math.isnan(dec[0].result.cum_log_probs[0])
        assert (require_step_result(dec[0]).row_flags & wc.ROW_FLAG_HAS_CUM_LOGPROB) != 0

        assert require_step_result(dec[1]).cum_log_probs is None
        assert (require_step_result(dec[1]).row_flags & wc.ROW_FLAG_HAS_CUM_LOGPROB) == 0

        assert require_step_result(dec[2]).cum_log_probs is not None
        assert len(dec[2].result.cum_log_probs) == 1
        assert math.isclose(dec[2].result.cum_log_probs[0], -1.75, rel_tol=1e-6)
        assert (require_step_result(dec[2]).row_flags & wc.ROW_FLAG_HAS_CUM_LOGPROB) != 0

    assert dec_fast[0].result.cum_log_probs is not None
    assert math.isnan(dec_fast[0].result.cum_log_probs[0])
    assert dec_fast[1].result.cum_log_probs is None
    assert dec_fast[2].result.cum_log_probs is not None
    assert math.isclose(dec_fast[2].result.cum_log_probs[0], -1.75, rel_tol=1e-6)
