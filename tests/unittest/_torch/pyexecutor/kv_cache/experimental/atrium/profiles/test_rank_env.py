"""A role's rank settings rendered for a launcher (atrium/profiles/rankenv.py, ``python3 -m tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.profiles env``):
every ``<role>.rank.*`` value of a key or of one facet as ``export NAME="${NAME:-value}"  # file:line``, in the form
the rank parses, the launcher's own environment winning."""
import os
import re
import shutil
import subprocess
import sys

import pytest

try:
    import tomllib
except ImportError:  # (Python < 3.11)
    import tomli as tomllib

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.profiles import Resolver, rankenv  # noqa: E402
from vendored import LAUNCHER_PATH  # noqa: E402

REF = "trtllm/muse-spark-nvfp4/gb300-nvl72/dep4/dep16/test"
KEY_FILE = f"deployments/keys/{REF}/profile.toml"
#: where the sources a rendered line names are relative to: the deployments folder's parent
BASE = os.path.dirname(Resolver().root)
LINE = re.compile(r'^export ([A-Z0-9_]+)="\$\{\1:-(.*)\}"  # (\S+):(\d+)$')


def rendered(spec, role):
    """{variable: (value, file, line)} of the lines, after checking the header and each line's form."""
    lines = rankenv.env_lines(spec, role)
    assert lines[0].startswith(f"# atrium rank settings of {spec}, role {role}: {len(lines) - 1} values")
    out = {}
    for ln in lines[1:]:
        m = LINE.match(ln)
        assert m, ln
        out[m.group(1)] = (m.group(2), m.group(3), int(m.group(4)))
    return out


def names_line(path, line, name):
    """The file's line ``line`` sets ``name`` (the source a rendered line names is where the value is)."""
    with open(os.path.join(BASE, path)) as f:
        text = f.read().splitlines()[line - 1]
    return re.match(rf"^\s*{name}\s*=", text) is not None


@pytest.mark.parametrize("role", ["ctx", "gen"])
def test_the_reference_key_renders_exactly_its_values(role):
    with open(os.path.join(BASE, KEY_FILE), "rb") as f:
        own = tomllib.load(f)["set"][role]["rank"]  # (the key's own reserves: they win over every facet)
    want = {"TRTLLM_ATRIUM": ("1", "deployments/facets/engine/trtllm.toml"),
            "TRTLLM_ATRIUM_CHECKSUM": ("0", "deployments/facets/engine/trtllm.toml"),
            "TRTLLM_ATRIUM_REWIND_TOKENS": ("1024", "deployments/facets/model/muse-spark-nvfp4.toml"),
            "TRTLLM_ATRIUM_HOST_UNIFIED": ("1", "deployments/facets/system/gb300-nvl72.toml"),
            "TRTLLM_ATRIUM_HOST_UNBOOST": ("1", "deployments/facets/system/gb300-nvl72.toml")}
    if role == "gen":
        want["TRTLLM_ATRIUM_GEN_LAND_GBPS"] = ("33,15", "deployments/facets/system/gb300-nvl72.toml")
    want.update({n: (",".join(str(x) for x in v) if isinstance(v, list) else str(v), KEY_FILE) for n, v in own.items()})
    assert {"TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB", "TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB_WORKER"} <= set(own)
    got = rendered(REF, role)
    assert {n: (v, f) for n, (v, f, _) in got.items()} == want
    assert all(names_line(f, ln, n) for n, (_, f, ln) in got.items()), got
    # the same values as the resolver's, in the rank's form (a list as "48,46")
    p = Resolver().resolve(REF)
    assert {n: v for n, (v, _, _) in got.items()} == {
        n.split(".", 2)[2]: rankenv.rank_form(x.value) for n, x in p.values.items() if n.startswith(f"{role}.rank.")}


def test_a_facet_alone():
    got = rendered("system=gb300-nvl72", "gen")
    sysf = "deployments/facets/system/gb300-nvl72.toml"
    assert {n: (v, f) for n, (v, f, _) in got.items()} == {
        "TRTLLM_ATRIUM_HOST_UNIFIED": ("1", sysf), "TRTLLM_ATRIUM_HOST_UNBOOST": ("1", sysf),
        "TRTLLM_ATRIUM_GEN_LAND_GBPS": ("33,15", sysf)}
    assert set(rendered("system=gb300-nvl72", "ctx")) == {"TRTLLM_ATRIUM_HOST_UNIFIED", "TRTLLM_ATRIUM_HOST_UNBOOST"}
    assert rendered("workload=test", "ctx") == {}, "a facet with no rank values renders its header only"
    # a role's layout family facet and a rule apply as in a key: DWDP's context reserve
    dwdp = rendered("trtllm/muse-spark-nvfp4/gb300-nvl72/dwdp8/dep16/test", "ctx")
    assert dwdp["TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB"][:2] == ("64", "deployments/rules/trtllm-gb300-dwdp-ctx.toml")


def test_values_take_the_form_the_rank_parses():
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import caps
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.platform import hostmem, unboost

    f = rankenv.rank_form
    assert (f([48, 48]), f([45, 43]), f(64), f(True), f(False), f(4.2e6), f(0.05), f("33,15")) == \
        ("48,48", "45,43", "64", "1", "0", "4200000", "0.05", "33,15")
    # the readers of the variables the keys set, given the rendered text (the rank's parsers, not a copy of them)
    assert [hostmem.numa_reserve_gib(f([45, 43]), n) for n in (0, 1, 2)] == [45.0, 43.0, 43.0]
    assert hostmem.numa_reserve_gib(f(64), 1) == 64.0
    assert unboost.enabled({"TRTLLM_ATRIUM_HOST_UNBOOST": f(True)})
    assert not unboost.enabled({"TRTLLM_ATRIUM_HOST_UNBOOST": f(False)})
    on = next(s for s in caps.SWITCHES if s.name == "TRTLLM_ATRIUM_HOST_UNIFIED").on
    assert on({"TRTLLM_ATRIUM_HOST_UNIFIED": f(1)}) and on({"TRTLLM_ATRIUM_HOST_UNIFIED": f(True)})
    assert int(f(1024)) == 1024 and int(f(4.2e6)) == 4200000
    # TRTLLM_ATRIUM_GEN_LAND_GBPS: genlanding.py splits it on commas, a float each
    assert [float(x) for x in f([33, 15]).split(",") if x.strip()] == [33.0, 15.0]
    # every rank value of every key renders to one of these forms
    for key in Resolver().keys():
        for name, v in Resolver().resolve(key).values.items():
            if name.split(".")[1:2] == ["rank"]:
                text = f(v.value)
                assert re.fullmatch(r"[0-9.]+(,[0-9.]+)*", text), (key, name, text)


def test_the_environment_wins_and_a_launcher_evaluates_the_lines(tmp_path):
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("no bash")
    env = {k: v for k, v in os.environ.items() if not k.startswith("TRTLLM_ATRIUM")}
    env.update(PYTHONPATH=os.pathsep.join([REPO, env.get("PYTHONPATH", "")]), TRTLLM_ATRIUM_CHECKSUM="1",
               TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB="")
    show = 'echo "$TRTLLM_ATRIUM_CHECKSUM|$TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB|$TRTLLM_ATRIUM_GEN_LAND_GBPS"'
    cmd = f'eval "$({sys.executable} -m tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.profiles env {REF} --role gen)" && {show}'
    out = subprocess.run([bash, "-c", cmd], env=env, capture_output=True, text=True, check=True).stdout.strip()
    own = rendered(REF, "gen")["TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB"][0]
    assert out == f"1|{own}|33,15", "the environment's value stays; an unset or empty one takes the profile's"
    f = tmp_path / "ctx.env"
    f.write_text("\n".join(rankenv.env_lines(REF, "ctx")) + "\n")
    out = subprocess.run([bash, "-c", f"source {f} && {show}"], env=env, capture_output=True, text=True,
                         check=True).stdout.strip()
    assert out == f"1|{rendered(REF, 'ctx')['TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB'][0]}|", out


def test_a_value_with_shell_characters_comes_back_whole():
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("no bash")
    text = 'a"b$c`d}e\\f g,h'
    line = f'export X="${{X:-{rankenv._quoted(text)}}}"; printf %s "$X"'
    out = subprocess.run([bash, "-c", line], env={}, capture_output=True, text=True, check=True).stdout
    assert out == text


def test_the_command_line():
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([LAUNCHER_PATH, os.environ.get("PYTHONPATH", "")]))

    def run(*args):
        return subprocess.run([sys.executable, "-m", "atrium.profiles", *args], env=env, capture_output=True, text=True)

    ok = run("env", REF, "--role", "ctx")
    assert ok.returncode == 0 and ok.stdout.splitlines() == rankenv.env_lines(REF, "ctx")
    bad = run("env", "workload=nosuch", "--role", "ctx")
    assert bad.returncode == 1 and "no facet" in bad.stderr
    assert run("env", REF, "--role", "host").returncode == 2
    with pytest.raises(ValueError, match="role"):
        rankenv.rank_values(REF, "host")
