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
        None if row.extra is None else row.extra.SerializeToString(),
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
    return field.label == FieldDescriptor.LABEL_REPEATED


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
        # An explicit NaN cum_logprob still emits the column and decodes as None.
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
    rows = [wc.FrameRow(handle=1, tokens=[3], extra=extra)]
    ack = pb.common_pb2.SubmitAck()
    expected = native.encode_frame(rows, frame_seq=1, acks=[ack])
    rows_bytes = [wc.FrameRow(handle=1, tokens=[3], extra=extra.SerializeToString())]
    assert native.encode_frame(rows_bytes, frame_seq=1, acks=[ack.SerializeToString()]) == expected
    with pytest.raises(ValueError):
        native.encode_frame([wc.FrameRow(handle=1, tokens=[3], extra=b"\xff\xff")], frame_seq=1)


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
    monkeypatch.setenv(_native.BACKEND_ENV, "python")
    assert _native.resolve() is None
    monkeypatch.setenv(_native.BACKEND_ENV, "cpp")
    assert _native.resolve() is native
    monkeypatch.setenv(_native.BACKEND_ENV, "auto")
    assert _native.resolve() is native
    assert _native.resolve(auto_native=False) is None
    assert _native.resolve("cpp", auto_native=False) is native
    monkeypatch.setenv(_native.BACKEND_ENV, "rust")
    with pytest.raises(ValueError):
        _native.resolve()
    monkeypatch.setattr(_native, "_native_module", None)
    assert _native.resolve("auto") is None
    with pytest.raises(ImportError):
        _native.resolve("cpp")


def test_writable_buffer_inputs_decoded_safely(native: ModuleType) -> None:
    """Writable buffer exporters (bytearray, memoryview) work and copy before releasing GIL."""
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
    assert dec_cpp[0].result.output_token_ids == [[42, 43]]
    assert dec_cpp[0].result.cached_tokens == 16
    assert dec_cpp[0].result.decoding_iter == 5
    assert dec_cpp[0].result.context_phase_params is None
    assert dec_cpp[1].client_id == 102
    assert dec_cpp[1].result.sequence_index == 1
    assert math.isclose(dec_cpp[1].result.cum_log_probs[0], -0.5, rel_tol=1e-6)
    assert math.isclose(dec_cpp[1].result.log_probs[0][0], -0.5, rel_tol=1e-6)
    assert dec_cpp[2].client_id == 103
    assert dec_cpp[2].result.output_token_ids == [[50], [60]]
    assert dec_cpp[2].result.log_probs[1][0][60].rank == 9
    assert math.isclose(dec_cpp[2].result.log_probs[1][0][60].logprob, -2.1, rel_tol=1e-5)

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
    assert math.isclose(dec_simple[2].result.log_probs[0][0], -0.4, rel_tol=1e-5)
    assert math.isclose(dec_simple[2].result.log_probs[1][0], -2.1, rel_tol=1e-5)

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
        ),
    )
    py_equiv = encode_step_responses_bytes(
        [equiv_rsp], frame_seq=12, iter_first=3, iter_last=3, emit_time_ns=999, backend="python"
    )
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
    assert dec_f[0].result.is_final is True and dec_f[0].result.is_request_done is True

    # 4. Real PyResult empty additional output dicts must NOT disable encode_step_fast,
    #    whereas non-empty additional outputs or routed_experts MUST trigger fallback (return None).
    empty_add_py_res = types.SimpleNamespace(
        _log_probs=lp_storage,
        _additional_context_outputs={"hidden": []},
        _additional_generation_outputs={"hidden": []},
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
        is not None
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
        _py_result=empty_add_py_res,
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

    # 5. Slotted serialized LlmResult (no __dict__) with spec_dec_totals / row_flags bails cleanly.
    class _SlottedRes:
        __slots__ = ("_result", "_py_result", "is_final", "cached_tokens", "spec_dec_totals")

        def __init__(self, raw: bytes) -> None:
            self._result = raw
            self._py_result = None
            self.is_final = False
            self.cached_tokens = 0
            self.spec_dec_totals = (3, 4)

    slotted_rsp = types.SimpleNamespace(
        client_id=205,
        request_id=205,
        result=_SlottedRes(raw_res_bytes),
        error_msg=None,
        has_error=lambda: False,
    )
    assert (
        native.encode_step_fast(
            [slotted_rsp], frame_seq=16, iter_first=3, iter_last=3, emit_time_ns=999
        )
        is None
    )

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
    assert proxy_decoded[2].result.output_token_ids == [[50], [60]]
    assert proxy_decoded[2].result.log_probs[1][0][60].rank == 9
    assert math.isclose(proxy_decoded[2].result.log_probs[1][0][60].logprob, -2.1, rel_tol=1e-5)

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
    assert math.isclose(proxy_decoded_simple[2].result.log_probs[0][0], -0.4, rel_tol=1e-5)
    assert math.isclose(proxy_decoded_simple[2].result.log_probs[1][0], -2.1, rel_tol=1e-5)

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
