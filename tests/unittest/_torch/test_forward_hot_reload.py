# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Standalone CPU contract tests of the forward hot reload session; no native imports."""

import gc
import hashlib
import importlib.util
import sys
import threading
import types
import unittest
import weakref
from pathlib import Path

try:
    import pytest
except ModuleNotFoundError:
    pass
else:
    pytestmark = pytest.mark.cpu_only

_SOURCE = (
    Path(__file__).resolve().parents[3] / "tensorrt_llm/_torch/_experimental/forward_hot_reload.py"
)
_spec = importlib.util.spec_from_file_location("_test_forward_hot_reload", _SOURCE)
runtime = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = runtime
_spec.loader.exec_module(runtime)

ADD = b"def forward(core, value): return core.weight + value\n"
SUB = b"def forward(core, value): return core.weight - value\n"


def candidate_modules():
    return {name for name in sys.modules if name.startswith("_trtllm_forward_candidate_")}


class Core:
    def __init__(self) -> None:
        self.weight = 3
        self.events = []

    def forward(self, value: int) -> int:
        return self.weight * value


class Adapter:
    """Records every lifecycle step; ``fail_at`` names the step that raises."""

    def __init__(self, core: Core) -> None:
        self.core = core
        self.graph = None
        self.fail_at = None

    def step(self, name: str) -> None:
        self.core.events.append(name)
        if self.fail_at == name:
            raise RuntimeError(f"{name} failed")

    def check_supported(self) -> None:
        if self.fail_at == "check":
            raise ValueError("unsupported mode")

    def retire_graphs(self) -> None:
        self.step("retire")
        self.graph = None

    def reset_state(self) -> None:
        self.step("reset")

    def warmup_and_capture(self) -> None:
        self.step("capture")
        self.graph = self.core.forward


class SessionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.core = Core()
        self.adapter = Adapter(self.core)
        self.session = runtime.ForwardHotReload(self.adapter)

    def tearDown(self) -> None:
        for name in candidate_modules():
            sys.modules.pop(name)

    def stage(self, source: bytes, session=None):
        session = session or self.session
        return session.prepare(source, hashlib.sha256(source).hexdigest())

    def activate(self, source: bytes, session=None):
        session = session or self.session
        candidate = self.stage(source, session)
        session.install()
        session.publish_ready()
        return candidate

    def test_install_publish_and_restore(self) -> None:
        with self.assertRaises(RuntimeError):
            self.session.publish_ready()  # nothing installed
        candidate = self.stage(ADD)
        self.assertEqual(self.core.forward(2), 6)  # staging binds nothing
        with self.assertRaises(RuntimeError):
            self.stage(SUB)  # one staged candidate at a time
        self.session.install()
        self.assertEqual(self.core.forward(2), 5)
        self.assertIs(self.core.forward.__self__, self.core)
        # Installed but not published: the coordinator publishes after every rank captured.
        status = self.session.status()
        self.assertEqual((status["state"], status["active_version"]), ("CAPTURING", "baseline"))
        self.session.publish_ready()
        self.assertEqual(self.session.status()["active_version"], candidate.version)
        self.session.prepare_restore()
        self.session.install()
        self.session.publish_ready()
        self.assertEqual(self.adapter.graph(2), 6)
        self.assertNotIn("forward", vars(self.core))

    def test_sha_mismatch_is_rejected_before_executing_source(self) -> None:
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.session.prepare(b"raise SystemExit('must not execute')", "0" * 64)
        self.assertEqual(self.session.status()["state"], "READY")

    def test_rejected_candidates_leave_the_baseline_untouched(self) -> None:
        for source in (
            b"def forward(:",
            b"value = 1",
            b"async def forward(core, value): return value",
            b"def forward(core, value): return value\ndef prepare(): pass",
            b"raise RuntimeError('import failed')",
            # Signatures the baseline's callers cannot use.
            b"def forward(core): return 42\n",
            b"def forward(core, value, extra): return value + extra\n",
            b"def forward(core, renamed): return renamed\n",
            None,  # the adapter refuses the host mode
        ):
            with self.subTest(source=source):
                self.adapter.fail_at = "check" if source is None else None
                modules = set(sys.modules)
                with self.assertRaises((ValueError, SyntaxError, RuntimeError)):
                    self.stage(source or ADD)
                self.assertEqual(self.session.status()["state"], "READY")
                self.assertEqual(self.core.forward(value=2), 6)
                self.assertEqual(set(sys.modules), modules)
                self.assertEqual(self.core.events, [])

    def test_signature_keeps_optional_keyword_and_variadic_calls(self) -> None:
        def original(core, value, /, bias=4, *, scale=2, **kwargs):
            return value

        self.core.forward = types.MethodType(original, self.core)
        session = runtime.ForwardHotReload(self.adapter)
        for source in (
            b"def forward(core, value, /, bias, *, scale=2, **kwargs): return value\n",
            b"def forward(core, value, /, bias=4, *, scale=2): return value\n",
            b"def forward(core, value, /, *, bias=4, scale=2, **kwargs): return value\n",
        ):
            with self.subTest(source=source), self.assertRaises(ValueError):
                self.stage(source, session)

        def variadic(core, value, *args, **kwargs):
            return value

        self.core.forward = types.MethodType(variadic, self.core)
        var_session = runtime.ForwardHotReload(self.adapter)
        with self.assertRaises(ValueError):
            self.stage(
                b"def forward(core, value, extra=0, *args, **kwargs): return value\n", var_session
            )
        self.stage(b"def forward(core, *args, **kwargs): return args[0]\n", var_session)
        var_session.abort_prepare()
        # Leading *args without a fixed receiver parameter still accepts core in args[0].
        self.stage(b"def forward(*args, **kwargs): return args[1]\n", var_session)
        var_session.abort_prepare()

        def posonly(core, value, /, *args, **kwargs):
            return value

        self.core.forward = types.MethodType(posonly, self.core)
        pos_session = runtime.ForwardHotReload(self.adapter)
        with self.assertRaises(ValueError):
            self.stage(
                b"def forward(core, renamed=0, *args, **kwargs): return renamed\n", pos_session
            )

        def kwonly(core, *args, option=0, **kwargs):
            return option

        self.core.forward = types.MethodType(kwonly, self.core)
        kw_session = runtime.ForwardHotReload(self.adapter)
        with self.assertRaises(ValueError):
            self.stage(b"def forward(core, option=0, *args, **kwargs): return option\n", kw_session)
        self.stage(
            b"def forward(core, *args, **kwargs): return kwargs.get('option', 0)\n", kw_session
        )
        kw_session.abort_prepare()

        def kwonly_no_kwargs(core, *args, option=0):
            return option

        self.core.forward = types.MethodType(kwonly_no_kwargs, self.core)
        no_kw_session = runtime.ForwardHotReload(self.adapter)
        with self.assertRaises(ValueError):
            self.stage(b"def forward(core, option=0, *args): return option\n", no_kw_session)
        self.stage(b"def forward(core, *args, option=0): return option\n", no_kw_session)
        no_kw_session.abort_prepare()
        self.activate(
            b"def forward(core, value, /, bias=4, *, scale=2, **kwargs):\n"
            b"    return value + bias + scale + sum(kwargs.values())\n",
            session,
        )
        # Without *args, inserting a new positional-or-keyword slot before existing positional slots
        # collides when passed by keyword alongside positional args; placing it after is safe.
        with self.assertRaises(ValueError):
            self.stage(
                b"def forward(core, value, /, extra=0, bias=4, *, scale=2, **kwargs):\n"
                b"    return value + extra + bias + scale\n",
                session,
            )
        self.stage(
            b"def forward(core, value, /, bias=4, extra=0, *, scale=2, **kwargs):\n"
            b"    return value + bias + extra + scale\n",
            session,
        )
        session.abort_prepare()
        self.assertEqual(self.core.forward(2, bias=5, scale=3, extra=7), 17)
        session.prepare_restore()
        session.install()
        session.publish_ready()
        # Candidate whose first parameter collides with a baseline keyword argument must be rejected
        # during prepare (before graph retirement), not fail later with multiple values for argument.
        with self.assertRaises(ValueError):
            self.stage(b"def forward(bias, *args, **kwargs): return bias\n", session)
        with self.assertRaises(ValueError):
            self.stage(b"def forward(scale, *args, **kwargs): return scale\n", session)
        self.activate(
            b"def forward(core, *args, **kwargs): return args[0] + kwargs['bias']", session
        )
        self.assertEqual(self.core.forward(2, bias=5), 7)
        # Leading *args without a fixed receiver parameter still accepts core in args[0].
        self.activate(b"def forward(*args, **kwargs): return args[1] + kwargs['bias']", session)
        self.assertEqual(self.core.forward(2, bias=5), 7)

    def test_install_order(self) -> None:
        """Retire, clean up the old candidate, bind, prepare, reset, capture, reset again."""

        class OrderedAdapter(Adapter):
            def reset_captured_state(self) -> None:
                self.step("reset-captured")

            def note_install_step(self, step: str) -> None:
                self.core.events.append(step)

        self.adapter = OrderedAdapter(self.core)
        self.session = runtime.ForwardHotReload(self.adapter)
        self.core.adapter = self.adapter
        old = self.activate(
            ADD + b"def prepare(core):\n"
            b"    global scratch\n"
            b"    scratch = set()\n"
            b"def cleanup(core):\n"
            b"    core.events.append('cleanup' if core.adapter.graph is None else 'graph-alive')\n"
        )
        old_module = weakref.ref(sys.modules[old.module_name])
        scratch = weakref.ref(
            sys.modules[old.module_name].scratch, lambda _: self.core.events.append("released")
        )
        if gc.isenabled():
            gc.disable()
            self.addCleanup(gc.enable)
        self.core.events.clear()
        self.activate(SUB + b"def prepare(core): core.events.append('prepare')\n")
        self.assertEqual(
            self.core.events,
            ["retire", "cleanup", "released", "cleaned", "bound", "prepare", "reset", "capture"]
            + ["reset-captured"],
        )
        self.assertIsNone(scratch())
        self.assertIsNone(old_module())
        self.assertNotIn(old.module_name, sys.modules)

    def test_failure_after_mutation_fences_and_retains(self) -> None:
        cases = {
            "retire": ("retire", ADD),
            "capture": ("capture", ADD),
            "candidate prepare": (None, ADD + b"def prepare(core): raise RuntimeError('x')\n"),
            "previous cleanup": (None, ADD),
            "host fence while capturing": (None, ADD),
        }
        for name, (fail_at, source) in cases.items():
            with self.subTest(name):
                self.setUp()
                if name == "previous cleanup":
                    self.activate(SUB + b"def cleanup(core): raise RuntimeError('x')\n")
                candidate = self.stage(source)
                self.adapter.fail_at = fail_at
                if name == "host fence while capturing":
                    self.session.install()
                    self.session.fail("watchdog timeout", release_on_close=True)
                else:
                    with self.assertRaises(RuntimeError):
                        self.session.install()
                self.assertEqual(self.session.status()["state"], "FAILED")
                for operation in (
                    self.session.publish_ready,
                    self.session.prepare_restore,
                    self.session.abort_prepare,
                    self.session.close,
                ):
                    with self.assertRaises(RuntimeError):
                        operation()
                self.assertIn(candidate.module_name, sys.modules)
                self.tearDown()
        # A close whose candidate cleanup fails also fences and retains.
        self.setUp()
        candidate = self.activate(
            ADD + b"scratch = set()\n"
            b"def cleanup(core): raise RuntimeError('close cleanup failed')\n"
        )
        scratch = weakref.ref(sys.modules[candidate.module_name].scratch)
        with self.assertRaisesRegex(RuntimeError, "close cleanup failed"):
            self.session.close()
        self.assertEqual(self.session.status()["state"], "FAILED")
        self.assertIn(candidate.module_name, sys.modules)
        self.assertIsNotNone(scratch())

    def test_fence_during_a_callback_cannot_be_overwritten(self) -> None:
        """A fence during reset_state keeps its error and stops the install before before_warmup."""
        entered, resume = threading.Event(), threading.Event()

        def paused_reset():
            self.core.events.append("reset")
            entered.set()
            resume.wait(2)

        self.adapter.reset_state = paused_reset
        self.stage(ADD)
        errors = []
        worker = threading.Thread(
            target=lambda: errors.append(
                self.assertRaises(
                    RuntimeError,
                    lambda: self.session.install(
                        before_warmup=lambda: self.core.events.append("before_warmup")
                    ),
                )
            )
        )
        worker.start()
        self.assertTrue(entered.wait(2))
        self.session.fail("watchdog timeout")
        steps = list(self.core.events)
        resume.set()
        worker.join(2)
        self.assertEqual(len(errors), 1)
        self.assertEqual(self.core.events, steps)  # no lifecycle step after the fence
        status = self.session.status()
        self.assertEqual(
            (status["state"], status["active_version"], status["error"]),
            ("FAILED", "baseline", "watchdog timeout"),
        )

    def test_fence_while_ready_or_preparing_still_closes_and_releases(self) -> None:
        for published in (True, False):
            with self.subTest(published=published):
                self.setUp()
                candidate = (self.activate if published else self.stage)(ADD)
                self.session.fail("coordinator fence", release_on_close=True)
                with self.assertRaises(RuntimeError):
                    self.stage(SUB)
                self.session.close()
                self.assertEqual(self.session.status()["state"], "CLOSED")
                self.assertNotIn(candidate.module_name, sys.modules)
                self.assertEqual(self.core.forward(2), 6)

    def test_restore_and_close_reinstate_the_original_forward_attribute(self) -> None:
        def original(value):
            return value + 77

        self.core.forward = original
        session = runtime.ForwardHotReload(self.adapter)
        self.activate(ADD, session)
        session.prepare_restore()
        session.install()
        session.publish_ready()
        self.assertIs(vars(self.core)["forward"], original)
        self.activate(ADD, session)
        session.close()
        self.assertIs(vars(self.core)["forward"], original)

    def test_close_and_abort_remove_the_candidate_module(self) -> None:
        hooks = (
            b"scratch = set()\n"
            b"def prepare(core): core.events.append('prepare')\n"
            b"def cleanup(core): core.events.append('cleanup')\n"
        )
        staged = self.stage(ADD + hooks)
        reference = weakref.ref(sys.modules[staged.module_name])
        scratch = weakref.ref(sys.modules[staged.module_name].scratch)
        self.session.abort_prepare()
        self.assertIsNone(scratch())
        self.assertIsNone(reference())
        self.assertEqual(self.core.events, [])  # staging runs no hook
        active = self.activate(ADD + hooks)
        scratch = weakref.ref(sys.modules[active.module_name].scratch)
        self.core.events.clear()
        self.session.close()
        self.assertIsNone(scratch())
        self.assertEqual(self.core.events, ["retire", "cleanup"])  # no recapture
        self.assertNotIn(active.module_name, sys.modules)
        self.assertNotIn("forward", vars(self.core))
        self.assertEqual(self.session.status()["state"], "CLOSED")
        self.session.close()
        with self.assertRaises(RuntimeError):
            self.stage(ADD)

    def test_kv_compatible_requires_active_and_pending(self) -> None:
        class KeepCacheAdapter(Adapter):
            def begin_install(self, *, kv_compatible: bool) -> None:
                self.core.events.append(("begin", kv_compatible))

            def install_report(self):
                return {"planned": self.core.events[0][1]}

        self.adapter = KeepCacheAdapter(self.core)
        self.session = runtime.ForwardHotReload(self.adapter)
        compatible = f"{runtime.KV_COMPATIBLE_ATTR} = True\n".encode() + ADD
        truthy = f"{runtime.KV_COMPATIBLE_ATTR} = 1\n".encode() + SUB
        plans = []
        for stage in (compatible, None, truthy, None, None, truthy, compatible):
            self.core.events.clear()
            if stage is None:
                self.session.prepare_restore()
                self.session.install()
                self.session.publish_ready()
            else:
                self.activate(stage)
            self.assertEqual(self.core.events[1], "retire")  # planned before any mutation
            plans.append(self.session.status()["kv_cache"]["planned"])
        # baseline->compatible, back, ->undeclared, back (it wrote KV), baseline->baseline,
        # ->undeclared, undeclared->compatible.
        self.assertEqual(plans, [True, True, False, False, True, False, False])

    def test_reloads_of_one_source_get_fresh_modules_with_a_stable_filename(self) -> None:
        source = b"count = 0\n" + ADD
        first = self.activate(source)
        sys.modules[first.module_name].count = 9
        second = self.stage(source)
        self.assertNotEqual(first.module_name, second.module_name)
        self.assertEqual(sys.modules[second.module_name].count, 0)
        # Kernel caches key on co_filename: it names the source, not the load.
        filenames = {
            vars(sys.modules[c.module_name])["forward"].__code__.co_filename
            for c in (first, second)
        }
        self.assertEqual(filenames, {f"<_trtllm_forward_candidate_{first.sha256}>"})


if __name__ == "__main__":
    unittest.main()
