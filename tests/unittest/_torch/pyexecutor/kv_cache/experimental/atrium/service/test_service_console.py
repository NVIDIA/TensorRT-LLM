"""The directory service keeps serving when its console or its stats file cannot be written (a full disk or quota)."""
import errno
import io

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service.main import _append_stats, _LossyStream


class _Refusing(io.StringIO):
    """A stream on a filesystem that refuses writes, as a full project quota does (EDQUOT)."""

    def write(self, text):
        raise OSError(errno.EDQUOT, "Disk quota exceeded")

    def flush(self):
        raise OSError(errno.EDQUOT, "Disk quota exceeded")


def test_a_refused_console_write_costs_the_line_not_the_process():
    s = _LossyStream(_Refusing())
    print("[atrium-svc] admits 1", file=s, flush=True)  # (print's write and its flush both fail)
    try:
        raise ValueError("a handler error")
    except ValueError as exc:  # (the error path prints too, and must not raise from inside the handler)
        print(f"[atrium-svc] ERROR handling: {exc!r}", file=s, flush=True)
    assert s.lost >= 4


def test_a_working_console_is_unchanged():
    buf = io.StringIO()
    s = _LossyStream(buf)
    print("one line", file=s, flush=True)
    assert buf.getvalue() == "one line\n" and s.lost == 0
    assert s.getvalue() == "one line\n"  # (anything else goes to the wrapped stream)


def test_a_refused_stats_line_is_reported_not_raised(tmp_path, monkeypatch):
    path = tmp_path / "atrium_stats.jsonl"
    assert _append_stats(str(path), {"t": 1, "counters": {}})
    assert path.read_text().count("\n") == 1

    def refuse(*args, **kwargs):
        raise OSError(errno.EDQUOT, "Disk quota exceeded")

    monkeypatch.setattr("builtins.open", refuse)
    assert _append_stats(str(path), {"t": 2, "counters": {}}) is False
