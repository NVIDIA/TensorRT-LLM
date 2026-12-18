"""Schema and binary codec: every table round-trips, enums and buckets are consistent, torn files read."""
import math
import os
import random

import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.metrics import codec, schema as S

pytestmark = pytest.mark.usefixtures("metrics_reset")


def _value(typ, rng):
    if typ == "t":
        return rng.choice([rng.uniform(0, 1e5), float("nan")])
    if typ in ("i8", "dev"):
        return rng.randrange(-1, 1000)
    if typ == "f8":
        return rng.choice([rng.uniform(-1e12, 1e12), float("nan"), 0.0])
    if typ == "str":
        return rng.choice(["", "ctx0.1", "Ünïcode ✓", "x" * 40])
    return rng.randrange(10 ** 9)  # ref (int)


def test_tables_well_formed():
    for name, cols in S.TABLES.items():
        assert cols[0] == ("t", "t"), name
        names = [c for c, _ in cols]
        assert len(set(names)) == len(names), name
        assert all(t in ("t", "i8", "f8", "str", "dev", "ref") for _, t in cols), name
    assert list(S.TABLE_IDS) == list(S.TABLES)
    for k, v in S.ENUMS.items():
        assert len(set(v)) == len(v), k
    assert len(S.COUNTERS) == len(set(S.COUNTERS)) < S.MAX_COUNTERS
    assert len(S.HISTS) == len({h for h, _ in S.HISTS}) < S.MAX_HISTS


def test_every_table_round_trips():
    rng = random.Random(7)
    for name in S.TABLES:
        rows = [tuple(_value(t, rng) for t in S.TYPES[name]) for _ in range(50)]
        ch = codec.table_chunk(name, S.COLS[name], S.TYPES[name], rows)
        (kind, h, pl), = list(codec.read_chunks(_tmpfile(ch)))
        assert kind == codec.KIND_TABLE and h["tb"] == name and h["n"] == 50
        out = codec.decode_payload(h, pl)
        for j, (c, typ) in enumerate(S.TABLES[name]):
            for i, r in enumerate(rows):
                got, want = out[c][i], r[j]
                if typ == "t":
                    assert (got == -2 ** 63) if want != want else got == round(want * 1e9), (name, c)
                elif typ == "f8":
                    assert (math.isnan(got) if want != want else got == want), (name, c)
                else:
                    assert got == want, (name, c, got, want)


def test_ref_column_keeps_ints_and_text():
    for refs, typ in (([1, 2, 3], "i8"), (["a", "b", "c"], "str"), ([1, "b", None], "str")):
        cols, payload = codec.encode_columns(["req"], ["ref"], [refs])
        assert cols[0][1] == typ
        out = codec.decode_payload({"n": 3, "cols": cols}, payload)["req"]
        assert [str(x) for x in out] == [("" if x is None else str(x)) for x in refs]


def test_bucket_bounds_contain_values():
    for v in [0, 1, 2, 3, 7, 8, 100, 999, 12345, 2 ** 40 + 17, 2 ** 62]:
        b = S.bucket(v)
        lo, hi = S.bucket_bounds(b)
        assert lo <= v < hi or (v == 0 and b == 0), (v, b, lo, hi)
        assert 0 <= b < S.NB
    # 4 buckets per octave: relative width 1.25 at most
    for b in range(8, 200):
        lo, hi = S.bucket_bounds(b)
        assert hi / lo <= 1.25 + 1e-9


def test_vectorized_bucket_matches_scalar():
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.metrics.recorder import _vbucket

    vals = [0, 1, 2, 3, 5, 8, 9, 15, 16, 1000, 123456789, 2 ** 50 + 3]
    assert _vbucket(vals).tolist() == [S.bucket(v) for v in vals]


def test_torn_tail_is_ignored(tmp_path):
    rows = [(1.0, 3, 2, 0, 1.5)] * 4
    ch = codec.table_chunk("device", S.COLS["device"], S.TYPES["device"], rows)
    p = tmp_path / "x.atm"
    p.write_bytes(ch + ch + ch[: len(ch) // 2])
    assert [h["n"] for _, h, _ in codec.read_chunks(str(p))] == [4, 4]


_files = []


def _tmpfile(data):
    import tempfile

    fd, path = tempfile.mkstemp(suffix=".atm")
    os.write(fd, data)
    os.close(fd)
    _files.append(path)
    return path
