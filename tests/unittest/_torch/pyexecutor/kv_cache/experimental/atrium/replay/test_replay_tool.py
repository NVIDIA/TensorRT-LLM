"""The message replay tool itself (replay_check.py, replay_service.py): its verdicts, its sets and that a pass is
repeatable."""
import json
import os
import subprocess
import sys

import replay_check as R

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_compare_passes_only_on_identical_repeatable_scenarios():
    a = {"s1": (3, "aa"), "s2": (5, "bb"), "s3": (1, "cc")}
    b = {"s1": (3, "aa"), "s2": (5, "bb"), "s3": (1, "xx")}  # s3 is not repeatable on the base
    s = R.compare(a, b, {"s1": (3, "aa"), "s2": (5, "zz")})
    assert s["repeatable"] == 2 and s["messages"] == 8
    assert s["differs"] == ["s2"] and s["identical"] == 1 and s["not_repeatable"] == ["s3"]
    s = R.compare(a, b, dict(a))
    assert s["differs"] == [] and s["identical"] == 2


def test_no_scenario_is_a_failed_run(tmp_path):
    assert R.compare({}, {}, {})["repeatable"] == 0
    # a base without the flow tests is refused, and so is a branch equal to the base
    assert R.main([str(tmp_path), ROOT]) == 2
    assert R.main([ROOT, ROOT]) == 2


def test_a_scenario_replays_to_the_same_messages():
    env = dict(os.environ, DET_CLOCK="1")
    cmd = [sys.executable, R.SERVICE, ROOT, "test_rewind_resume"]
    outs = [subprocess.run(cmd, capture_output=True, text=True, env=env, check=True).stdout.splitlines()[-1]
            for _ in range(2)]
    assert outs[0] == outs[1]
    n, h = next(iter(json.loads(outs[0]).values()))
    assert n > 0 and "!" not in h
    assert R.scenario_functions(ROOT)[0].startswith("test_")


def test_every_set_names_modules_of_this_tree_and_scenarios_in_them():
    todo, missing = R.units(ROOT)
    assert not missing
    names = {u[0] for u in todo}
    assert names == {n for n, _ in R.SETS} == {"dep", "dwdp-ctx", "tep-gen", "tep-ctx", "switches-on", "sglang",
                                                "sglang-deployed", "sglang-heads"}
    assert all(u[4].startswith("test_") for u in todo)
    # one label per (set, module, environment): switches-on labels carry their switch
    labels = {(u[0], u[3]) for u in todo}
    assert ("switches-on", "test_trtllm_flow[RELEASE_AT_LAST_USE=1]") in labels
    assert ("dep", "test_trtllm_flow") in labels and ("dwdp-ctx", "test_trtllm_flow") in labels
    only, _ = R.units(ROOT, ["tep-gen"])
    assert {u[0] for u in only} == {"tep-gen"}


def test_a_pass_sees_only_its_sets_atrium_variables(monkeypatch):
    monkeypatch.setenv("TRTLLM_ATRIUM_STAGE_GIB", "9")
    monkeypatch.setenv("ATRIUM_SGL_P_HBM", "1")  # (every adapter's variables)
    monkeypatch.setenv("UNRELATED", "1")
    monkeypatch.setenv("ATRIUM_PERF_TESTS", "1")  # (the wall-clock checks stay skipped: a pass's clock is no wall clock)
    env = R.clean_env({"TRTLLM_ATRIUM_RELEASE_AT_LAST_USE": "1"})
    assert "TRTLLM_ATRIUM_STAGE_GIB" not in env and "ATRIUM_SGL_P_HBM" not in env and env["UNRELATED"] == "1"
    assert "ATRIUM_PERF_TESTS" not in env
    assert env["TRTLLM_ATRIUM_RELEASE_AT_LAST_USE"] == "1"


def test_another_module_replays_through_the_same_runner():
    env = R.clean_env({"DET_CLOCK": "1", "REPLAY_MODULE": "tests/contract/test_tep_member.py"})
    name = R.scenario_functions(ROOT, "tests/contract/test_tep_member.py")[0]
    out = subprocess.run([sys.executable, R.SERVICE, ROOT, name], capture_output=True, text=True, env=env,
                         check=True).stdout.splitlines()[-1]
    res = json.loads(out)
    assert res and all(n > 0 for n, _h in res.values())


def test_a_scenario_that_ends_with_an_exception_fails_and_a_skipped_test_is_none(tmp_path):
    """A scenario that ends with an exception ran only part of its flow: its hash is tagged and its test function
    fails that pass (never accepted). A test pytest skips is not replayed; a string skipif condition is refused."""
    mod = tmp_path / "test_tiny.py"
    mod.write_text("import pytest\n\n\n@pytest.mark.skipif(True, reason='opt-in')\ndef test_skipped():\n    pass\n\n\n"
                   "def test_ends_early():\n    assert False\n\n\ndef test_runs():\n    pass\n")
    env = R.clean_env({"DET_CLOCK": "1", "REPLAY_MODULE": str(mod)})
    out = subprocess.run([sys.executable, R.SERVICE, ROOT, "test_skipped", "test_ends_early", "test_runs"],
                         capture_output=True, text=True, env=env, check=True).stdout.splitlines()[-1]
    res = json.loads(out)
    assert sorted(res) == ["test_ends_early", "test_runs"]
    assert res["test_ends_early"][1].endswith("!AssertionError") and "!" not in res["test_runs"][1]
    res = {"dep:test_trtllm_flow:test_a[1]": (3, "ab!AssertionError"), "dep:test_trtllm_flow:test_a[2]": (3, "ab"),
           "switches-on:test_trtllm_flow[X=1]:test_b": (2, "cd!KeyError"), "dep:test_trtllm_flow:test_c": (2, "ef")}
    early = R.ended_early({"branch": res})
    assert early == ["branch:dep.test_trtllm_flow.test_a", "branch:switches-on.test_trtllm_flow[X=1].test_b"]
    # on the base, a scenario the branch declares by name (it makes it run to its end) is not counted; on the branch it is
    fixed = {"dep:test_trtllm_flow:test_a[1]"}
    assert R.ended_early({"base1": res, "branch": res}, fixed) == [
        "base1:switches-on.test_trtllm_flow[X=1].test_b", "branch:dep.test_trtllm_flow.test_a",
        "branch:switches-on.test_trtllm_flow[X=1].test_b"]
    mod.write_text("import pytest\n\n\n@pytest.mark.skipif('True', reason='x')\ndef test_x():\n    pass\n")
    p = subprocess.run([sys.executable, R.SERVICE, ROOT, "test_x"], capture_output=True, text=True, env=env)
    assert p.returncode != 0 and "string condition" in p.stderr


def test_a_pass_without_a_result_keeps_how_its_process_ended(tmp_path, monkeypatch):
    """A pass's .err starts with its exit status or the signal that ended it: a process killed from outside leaves no
    stderr of its own (once two passes of a gate failed with an empty .err, and nothing said why)."""
    unit = ("dep", "tests/test_trtllm_flow.py", {}, "test_trtllm_flow", "test_rewind_resume")
    killed = "import os, signal\nos.kill(os.getpid(), signal.SIGKILL)\n"
    for body, want in ((killed, "ended by SIGKILL (exit status -9)"), ("import sys\nsys.exit(3)\n", "exit status 3"),
                       ("pass\n", "exit status 0 without a result line")):
        script = tmp_path / "pass.py"
        script.write_text(body)
        monkeypatch.setattr(R, "SERVICE", str(script))
        assert R.run_one(ROOT, unit, str(tmp_path), "base1", 60) is None
        err = (tmp_path / "base1.dep.test_trtllm_flow.test_rewind_resume.err").read_text()
        assert err.splitlines()[0].startswith(want), err


def test_declared_differences_are_accepted_and_stale_ones_fail():
    differs = ["dep:test_trtllm_flow:test_a[1]", "dep:test_trtllm_flow:test_b"]
    failed = ["branch:dep.test_trtllm_flow.test_gone", "base1:dep.test_trtllm_flow.test_c"]
    pats = [("dep:test_trtllm_flow:test_a*", "renamed"), ("dep:test_trtllm_flow:test_gone", "removed"),
            ("dwdp-ctx:*:test_never", "stale")]
    d, f, acc, stale = R.accept(differs, failed, pats)
    assert d == ["dep:test_trtllm_flow:test_b"], "an undeclared difference still fails"
    assert f == ["base1:dep.test_trtllm_flow.test_c"], "a failed base pass is never accepted"
    assert acc == ["dep:test_trtllm_flow:test_a[1]", "dep:test_trtllm_flow:test_gone"]
    assert stale == ["dwdp-ctx:*:test_never"]
    # a removed test function differs and fails its branch pass: named once
    _, _, acc, _ = R.accept(["dep:test_trtllm_flow:test_gone"], ["branch:dep.test_trtllm_flow.test_gone"],
                            [("dep:test_trtllm_flow:test_gone", "removed")])
    assert acc == ["dep:test_trtllm_flow:test_gone"]
    # a switches-on label holds dots and brackets: the set and the function are split off at their own ends
    d, f, acc, stale = R.accept([], ["branch:switches-on.test_trtllm_flow[GEN_CAP_GRACE_S=5].test_x"],
                                [("switches-on:test_trtllm_flow[[]GEN_CAP_GRACE_S=5]:test_x", "gone")])
    assert (d, f, stale) == ([], [], []) and acc == ["switches-on:test_trtllm_flow[GEN_CAP_GRACE_S=5]:test_x"]


def test_this_trees_declared_differences_parse():
    assert all(isinstance(p, str) and cause for p, cause in R.accepted_patterns(ROOT))


def test_a_moved_module_is_found_at_its_path_in_each_tree(tmp_path, monkeypatch):
    old, new = "tests/test_old_place.py", "tests/core/test_new_place.py"
    (tmp_path / "tests").mkdir()
    (tmp_path / old).write_text("def test_one():\n    pass\n")
    monkeypatch.setattr(R, "MOVED", {old: new})
    assert R.resolve(str(tmp_path), new) == old and R.scenario_functions(str(tmp_path), new) == ["test_one"]
    assert R.resolve(str(tmp_path), "tests/nowhere.py") is None


def test_a_whole_run_entry_accepts_only_a_scenario_that_keeps_its_message_count():
    """A pattern of stars alone names no scenario: it declares a change of encoding, so a scenario it alone accepts
    keeps its message count; a named entry may change anything."""
    k1, k2 = "dep:test_trtllm_flow:test_a", "dep:test_trtllm_flow:test_b"
    counts = {k1: (40, 40), k2: (40, 38)}
    d, _, acc, stale = R.accept([k1, k2], [], [("*", "a renamed field")], counts)
    assert d == [k2] and acc == [k1] and stale == []
    d, _, acc, _ = R.accept([k1, k2], [], [("*", "a renamed field"), ("*:*:test_b", "a removed switch")], counts)
    assert d == [] and acc == [k1, k2]
    assert R.whole("*") and R.whole("**") and not R.whole("*:*:test_b")


def test_a_range_attributes_each_difference_to_a_commits_entry():
    entries = [("c1", "remove a switch", "dep:test_trtllm_flow:test_gone*", "removed"),
               ("c2", "rename a field", "*", "bytes only"),
               ("c3", "move to hold", "dep:test_trtllm_flow:test_world[[]4]", "hold")]
    gone, renamed, held, grown = ("dep:test_trtllm_flow:test_gone", "dep:test_trtllm_flow:test_x",
                                  "dep:test_trtllm_flow:test_world[4]", "dep:test_trtllm_flow:test_y")
    counts = {gone: (10, None), renamed: (10, 10), held: (10, 12), grown: (10, 11)}
    got, why = R.attribute([gone, renamed, held, grown], entries, counts)
    assert got[gone] == [("c1", "dep:test_trtllm_flow:test_gone*")]  # (a named entry first, the whole-run one not)
    assert got[renamed] == [("c2", "*")] and got[held] == [("c3", "dep:test_trtllm_flow:test_world[[]4]")]
    assert list(why) == [grown] and "message count changed (10 -> 11)" in why[grown]
    got, why = R.attribute([grown], entries[:1], counts)
    assert why == {grown: "no entry of the range declares it"}


def test_a_range_reads_each_commits_declarations(tmp_path):
    import shutil

    import pytest

    if shutil.which("git") is None:
        pytest.skip("needs git")
    env = {k: v for k, v in os.environ.items() if k not in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE")}

    def git(*args):
        subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
                       check=True, capture_output=True, env=env)

    git("init", "-q", "-b", "main")
    (tmp_path / "tests" / "replay").mkdir(parents=True)
    acc = tmp_path / R.ACCEPTED
    acc.write_text("difference = []\n")
    git("add", "-A")
    git("commit", "-q", "-m", "base")
    acc.write_text('[[difference]]\nscenarios = ["dep:*:test_gone"]\ncause = "removed"\n')
    git("commit", "-q", "-am", "remove it")
    acc.write_text("difference = []\n")
    git("commit", "-q", "-am", "empty again")
    commits, entries = R.range_entries(str(tmp_path), "HEAD~2..HEAD")
    assert [s for _, s in commits] == ["remove it", "empty again"]
    assert [(s, p, c) for _, s, p, c in entries] == [("remove it", "dep:*:test_gone", "removed")]


def test_a_range_names_the_set_rows_its_base_had_and_its_head_dropped(tmp_path, monkeypatch):
    (tmp_path / "tests" / "replay").mkdir(parents=True)
    (tmp_path / "tests" / "replay" / "replay_check.py").write_text(
        'SETS = (("dep", (("tests/a.py", {}), ("tests/b.py", {"X": "1"}))),)\n')
    monkeypatch.setattr(R, "SETS", (("dep", (("tests/a.py", {}), ("tests/c.py", {}))),))
    assert R._set_rows(str(tmp_path), []) == (["dep:tests/b.py[X=1]"], ["dep:tests/c.py"])


def test_parametrized_cases_follow_pytest_values_and_decorator_order(tmp_path):
    mod = tmp_path / "test_parameters.py"
    mod.write_text("""import pytest

@pytest.mark.parametrize("value", [(0,), (0, 1)])
def test_tuple(value):
    assert isinstance(value, tuple) and value in ((0,), (0, 1))

@pytest.mark.parametrize("left,right", [(1, 2), (3, 4)])
def test_multiple(left, right):
    assert right == left + 1

order = iter([("a", 1), ("b", 1), ("a", 2), ("b", 2)])
@pytest.mark.parametrize("outer", ["a", "b"])
@pytest.mark.parametrize("inner", [1, 2])
def test_stacked(outer, inner):
    assert (outer, inner) == next(order)
""")
    env = R.clean_env({"DET_CLOCK": "1", "REPLAY_MODULE": str(mod)})
    cmd = [sys.executable, R.SERVICE, ROOT, "test_tuple", "test_multiple", "test_stacked"]
    out = subprocess.run(cmd, capture_output=True, text=True, env=env, check=True).stdout.splitlines()[-1]
    res = json.loads(out)
    assert list(res) == ["test_tuple[(0,)]", "test_tuple[(0, 1)]", "test_multiple[1, 2]", "test_multiple[3, 4]",
                         "test_stacked['a', 1]", "test_stacked['b', 1]", "test_stacked['a', 2]",
                         "test_stacked['b', 2]"]
    assert all("!" not in h for _, h in res.values())
    p = subprocess.run([sys.executable, "-m", "pytest", str(mod), "-q"], capture_output=True, text=True, env=env,
                       check=False)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "8 passed" in p.stdout


def test_unsupported_parameter_ids_are_reported_instead_of_misbound(tmp_path):
    for label, decorator, error in (
            ("param", '@pytest.mark.parametrize("x", [pytest.param(1, id="one")])', "pytest.param"),
            ("ids", '@pytest.mark.parametrize("x", [1], ids=["one"])', "parametrize ids")):
        mod = tmp_path / f"test_{label}.py"
        mod.write_text(f"import pytest\n\n{decorator}\ndef test_value(x):\n    assert x == 1\n")
        env = R.clean_env({"DET_CLOCK": "1", "REPLAY_MODULE": str(mod)})
        p = subprocess.run([sys.executable, R.SERVICE, ROOT, "test_value"], capture_output=True, text=True, env=env,
                           check=False)
        assert p.returncode != 0 and error in p.stderr
