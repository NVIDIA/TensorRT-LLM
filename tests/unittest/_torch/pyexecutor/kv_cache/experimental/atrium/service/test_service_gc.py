"""The directory service's garbage-collector mode (--gc-mode freeze) and its memory figure."""
import gc
import sys

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service.main import _gc_freeze, _rss_mb


def test_gc_freeze_takes_the_survivors_out_of_the_collectors_view():
    """One collect-and-freeze step: what survives a full collection is frozen (no later collection walks it), and
    a frozen object is still freed by its reference count."""
    import weakref

    class Unit:
        pass

    try:
        x = Unit()
        w = weakref.ref(x)
        _gc_freeze()
        n = gc.get_freeze_count()
        assert n > 0
        del x
        assert w() is None  # (reference counting does not look at the freeze)
        # A second step adds what was made since. (Not a freeze-count comparison: in a shared pytest process other
        # frozen objects are freed by their reference counts between the two steps.)
        y = Unit()
        assert any(o is y for o in gc.get_objects())
        _gc_freeze()
        assert not any(o is y for o in gc.get_objects())
    finally:
        gc.unfreeze()


def test_rss_is_read_on_linux():
    assert _rss_mb() > 0 if sys.platform.startswith("linux") else _rss_mb() == 0
