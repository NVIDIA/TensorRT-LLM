# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""cols v1 (protocol.py's module doc): per-page arrays in the payload, named by the header's `cols`."""

import numpy as np
import pytest

from tensorrt_llm._torch.pyexecutor.kv_pool.protocol import (
    COL_DTYPES,
    pack_cols,
    pack_u64,
    unpack_cols,
)


def test_round_trip_every_dtype_aligned():
    arrays = [
        ("sig", "u64", [1, 2**64 - 1, 7]),
        ("run_seg", "u32", [3, 4, 5]),
        ("gen_page", "i32", [-1, 5]),
        ("flag", "u8", [1]),
        ("small", "u16", [65535]),
        ("wide", "i64", [-(2**63)]),
    ]
    header, payload = pack_cols({"op": "bind", "rid": "r"}, arrays)
    assert header["op"] == "bind" and header["rid"] == "r"
    assert header["cols"] == [[n, d, len(v)] for n, d, v in arrays]
    got = unpack_cols(header, payload)
    for name, dtype, values in arrays:
        assert got[name].dtype == np.dtype(COL_DTYPES[dtype])
        assert got[name].tolist() == values
    # each array starts 8-byte aligned in the payload
    off = 0
    for name, dtype, values in arrays:
        off += -off % 8
        assert (
            np.frombuffer(payload, dtype=COL_DTYPES[dtype], count=len(values), offset=off).tolist()
            == values
        )
        off += len(values) * np.dtype(COL_DTYPES[dtype]).itemsize
    assert off == len(payload)


def test_signatures_first_are_the_old_payload():
    sigs = [11, 22, 33]
    header, payload = pack_cols({"op": "bind"}, [("sig", "u64", sigs), ("run_cnt", "u32", [2, 2])])
    assert payload[:24] == pack_u64(sigs)  # a cols payload starts with the same 8 B words as before


def test_views_are_zero_copy_and_read_only():
    header, payload = pack_cols({"op": "x"}, [("a", "u32", np.arange(1000, dtype=np.uint32))])
    got = unpack_cols(header, payload)["a"]
    assert not got.flags.writeable and got.base is not None
    assert got.sum() == sum(range(1000))


def test_empty_and_no_cols():
    header, payload = pack_cols({"op": "x"}, [("a", "u64", []), ("b", "u8", [])])
    assert payload == b"" and {k: v.size for k, v in unpack_cols(header, payload).items()} == {
        "a": 0,
        "b": 0,
    }
    assert unpack_cols({"op": "x"}, b"") == {}


@pytest.mark.parametrize(
    "bad",
    [
        lambda h, p: (h, p + b"\0"),  # trailing bytes
        lambda h, p: (h, p[:-1]),  # cut short
        lambda h, p: (dict(h, cols=h["cols"] + [["a", "u8", 1]]), p + b"\0" * 8),  # a name twice
        lambda h, p: (dict(h, cols=[["a", "f32", 2]]), p),  # an unknown dtype
    ],
)
def test_malformed_is_value_error(bad):
    header, payload = pack_cols({"op": "x"}, [("a", "u32", [1, 2, 3])])
    h, p = bad(header, payload)
    with pytest.raises(ValueError):
        unpack_cols(h, p)


def test_pack_refuses_unknown_dtype():
    with pytest.raises(ValueError):
        pack_cols({"op": "x"}, [("a", "f64", [1.0])])
