"""One pass of the message replay (driven by replay_check.py; not a pytest module).

    [REPLAY_MODULE=tests/...py] [REPLAY_DUMP=DIR] python3 replay_service.py TREE TEST_NAME [TEST_NAME ...]

Runs the named scenarios of TREE/$REPLAY_MODULE (default tests/test_trtllm_flow.py, the flow scenarios) with the atrium
package of TREE, records every message
the directory service receives and sends (CLOCK round trips excluded) and prints one JSON line on stdout:
``{scenario: [messages, sha256 prefix]}``. The same hashes from two trees mean the service behaved byte-identically on
those flows. A scenario that ends with an exception ran only part of its flow: its hash carries "!" and the exception's
type, and replay_check.py counts its test function as failed in that pass. A test function pytest skips (a skip mark,
or a skipif mark whose condition holds: an opt-in check) is no scenario either. REPLAY_DUMP=DIR also writes each
scenario's messages to DIR/<scenario>.jsonl, one per line.

With DET_CLOCK=1 every clock read advances 1 ms, so the same sequence of reads gives the same times on any machine and
in any run. Times themselves are masked, but a change that adds a clock read on a DEP path (e.g. one more
``time.monotonic()`` per message) still changes the replay when no decision changes: periodic reports and timeouts
then fall on other messages.
"""
import hashlib
import json
import os
import sys

tree, names = sys.argv[1], sys.argv[2:]
if os.environ.get("DET_CLOCK") == "1":
    import itertools
    import time as _time

    _tick = itertools.count()
    _t0 = 1000.0
    _time.monotonic = lambda: _t0 + next(_tick) * 1e-3
    _time.perf_counter = _time.monotonic
    _time.time = lambda: 1.7e9 + next(_tick) * 1e-3
MODULE = os.environ.get("REPLAY_MODULE", "tests/test_trtllm_flow.py")
sys.path.insert(0, tree)
sys.path.insert(0, os.path.join(tree, "tests"))
sys.path.insert(0, os.path.join(tree, os.path.dirname(MODULE)))
os.chdir(tree)
import importlib.util  # noqa: E402
import inspect  # noqa: E402

import msgpack  # noqa: E402

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import service as S  # noqa: E402

_spec = importlib.util.spec_from_file_location(os.path.splitext(os.path.basename(MODULE))[0],
                                               os.path.join(tree, MODULE))
T = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = T
_spec.loader.exec_module(T)

log = []
DROP = {"boot", "export_boot", "c0"}  # process ids and a rank clock reading: they differ on every run by construction
DROP_VALUES = {"boots"}  # maps of process ids (a grant's owners' boots): their keys, the owners, stay


def norm(x):
    """Wall-clock values (floats: times, rates) and per-process ids are not behaviour: mask them."""
    if isinstance(x, float):
        return "F"
    if isinstance(x, dict):
        return {k: ("X" if k in DROP else {o: "X" for o in v} if k in DROP_VALUES and isinstance(v, dict) else norm(v))
                for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [norm(v) for v in x]
    return x


_handle = S.AtriumService.handle
_tick_fn = S.AtriumService.tick


def handle(self, name, msg, now):
    out = _handle(self, name, msg, now)
    if msg.get("t") != "clock":
        log.append(msgpack.packb(norm([name, msg, [(n, m) for n, m in out if m.get("t") != "clock"]]),
                                 use_bin_type=True, default=str))
    return out


def tick(self, now):
    out = _tick_fn(self, now)
    log.append(msgpack.packb(norm(["tick", [(n, m) for n, m in out if m.get("t") != "clock"]]), use_bin_type=True,
                             default=str))
    return out


S.AtriumService.handle = handle
S.AtriumService.tick = tick


def skipped(marks):
    """Whether pytest skips a test function with these marks (its own and its module's): a skip mark, or a skipif
    mark one of whose conditions holds. A string condition, which pytest evaluates, is refused: a pass would replay
    what pytest skips, or the reverse."""
    for m in marks:
        conds = [*m.args, *([m.kwargs["condition"]] if "condition" in m.kwargs else [])]
        if m.name == "skipif" and any(isinstance(c, str) for c in conds):
            raise ValueError(f"a skipif mark with a string condition: {conds}")
        if m.name == "skip" or (m.name == "skipif" and any(bool(c) for c in conds)):
            return True
    return False


def parameter_calls(fn):
    """Positional cases in pytest's decorator order; fixture-only functions are not replayed."""
    signature = inspect.signature(fn)
    calls = [{}]
    for mark in getattr(fn, "pytestmark", []):
        if mark.name != "parametrize":
            continue
        if mark.kwargs.get("ids") is not None:
            raise ValueError("replay does not support parametrize ids")
        parameter_set = type(sys.modules["pytest"].param(None))
        raw_names, values = mark.args[:2]
        values = list(values)
        names = [n.strip() for n in raw_names.split(",")] if isinstance(raw_names, str) else list(raw_names)
        wrap = isinstance(raw_names, str) and len(names) == 1
        expanded = []
        for case in calls:
            for value in values:
                if isinstance(value, parameter_set):
                    raise TypeError("replay does not support pytest.param")
                args = (value,) if wrap else tuple(value)
                if set(names) & case.keys():
                    raise ValueError("duplicate replay parameter names")
                expanded.append(dict(case, **dict(zip(names, args, strict=True))))
        calls = expanded
    if calls == [{}] and signature.parameters:
        return []
    return [tuple(case[name] for name in signature.parameters) for case in calls]


res = {}
_keep = []
_module_marks = getattr(T, "pytestmark", [])
_module_marks = _module_marks if isinstance(_module_marks, list) else [_module_marks]
for n in names:
    fn = getattr(T, n)
    calls = parameter_calls(fn)
    if skipped([*_module_marks, *getattr(fn, "pytestmark", [])]):
        continue  # a test pytest skips here (an opt-in check): no scenario of the replay either
    for args in calls:
        log.clear()
        # REPLAY_JUNK=n: keep n small objects of assorted sizes alive before each scenario (shifts memory addresses,
        # to show that a scenario does not depend on them)
        _keep.extend(type("J", (object,), {"a": i})() if i % 3 else [i] * (i % 40)
                     for i in range(int(os.environ.get("REPLAY_JUNK", "0"))))
        tag = ""
        try:
            fn(*args)
        except Exception as exc:  # noqa: BLE001 - it ended early: tagged, replay_check.py counts it as failed
            tag = "!" + type(exc).__name__
        key = f"{n}{list(args) if args else ''}"
        res[key] = (len(log), hashlib.sha256(b"".join(log)).hexdigest()[:16] + tag)
        if os.environ.get("REPLAY_DUMP"):  # every message of the scenario, one JSON line each (after the hash)
            os.makedirs(os.environ["REPLAY_DUMP"], exist_ok=True)
            with open(os.path.join(os.environ["REPLAY_DUMP"], key + ".jsonl"), "w") as f:
                for x in log:
                    f.write(json.dumps(msgpack.unpackb(x, raw=False, strict_map_key=False), default=str) + "\n")
print(json.dumps(res))
