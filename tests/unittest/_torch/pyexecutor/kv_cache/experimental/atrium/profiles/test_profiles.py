"""Keyed profiles, phase 1 (atrium/profiles, deployments/{facets,rules,keys}; deployments/README.md):
the key, the ownership rule, wildcards (layout families, rules), inheritance, provenance, that a profile holds atrium's
settings only (never the engine's configuration), the scoped-gate mapping, and that only the loader's callers read a
profile, on request."""
import os
import re
import sys
import textwrap

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.profiles import Key, Pattern, Resolver  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.profiles.__main__ import main  # noqa: E402

REF = "trtllm/muse-spark-nvfp4/gb300-nvl72/dep4/dep16/test"
DWDP16 = "trtllm/muse-spark-nvfp4/gb300-nvl72/dwdp16/dep16/test"


def tree(tmp_path, files):
    """A deployments folder of {relative path: TOML text}."""
    root = tmp_path / "deployments"
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(textwrap.dedent(text))
    return str(root)


def minimal(**extra):
    """One key, e/m/s/dep4/dep16/w, with every facet; ``extra`` adds or replaces files."""
    files = {
        "facets/engine/e.toml": "",
        "facets/model/m.toml": "",
        "facets/system/s.toml": "",
        "facets/ctx/dep4.toml": "",
        "facets/gen/dep16.toml": "",
        "facets/workload/w.toml": "",
        "keys/e/m/s/dep4/dep16/w/profile.toml": 'key = "e/m/s/dep4/dep16/w"\nstatus = "experimental"\n',
    }
    files.update(extra)
    return files


def test_key_and_pattern():
    k = Key.parse(DWDP16)
    assert str(k) == DWDP16 and k.layout("ctx") == ("dwdp", 16) and k.layout("gen") == ("dep", 16)
    for bad in ("trtllm/m/s/dep4/dep16", "trtllm/M/s/dep4/dep16/w", "a/b/c/d/e/f/g"):
        with pytest.raises(ValueError):
            Key.parse(bad)
    p = Pattern.parse("trtllm/*/gb300-nvl72/dwdp*/*/*")
    assert p.matches(k) and not p.matches(Key.parse(REF))
    assert p.fixed() == ("engine", "system", "ctx") and p.specificity() == 5


def test_the_repository_profiles_resolve():
    r = Resolver()
    assert r.validate() == [], r.validate()
    assert {str(k) for k in r.keys()} >= {REF, DWDP16}
    p = r.resolve(REF)
    assert p.status == "maintained"
    assert p.values["ctx.rank.TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB"].value == [48, 48]  # (the reference recipe's)


def test_a_profile_holds_no_engine_configuration(tmp_path):
    """The engine's arguments, environment and parallel shape are its recipe's; the engine's layout, modeling target
    and parallel shape are what it reports. A profile that sets or restates them does not load."""
    files = minimal(**{"facets/ctx/dep4.toml": 'kv_layout = "dep"\n[set.ctx.engine]\nmax_num_tokens = 8192\n'
                                              '[set.ctx.engine_env]\nTRTLLM_ENABLE_PDL = 1\n'
                                              '[set.ctx.shape]\ngpus_per_server = 4\n',
                       "facets/model/m.toml": 'checkpoint = "ck"\n'})
    errs = "\n".join(Resolver(tree(tmp_path, files)).validate())
    for name in ("ctx.engine.max_num_tokens", "ctx.engine_env.TRTLLM_ENABLE_PDL", "ctx.shape.gpus_per_server"):
        assert f"{name}: the engine's configuration belongs to its launch recipe" in errs, errs
    assert "'kv_layout' is not a table of a facet file" in errs and "'checkpoint' is not a table" in errs


def test_a_layout_family_facet_serves_a_size_without_its_own():
    """ctx DWDP8 has no facet of its own: its family's (ctx/dwdp.toml) applies alone."""
    r = Resolver()
    p = r.resolve("trtllm/muse-spark-nvfp4/gb300-nvl72/dwdp8/dep16/test")
    assert p.values["policy.ctx_hold"].via == "facet ctx dwdp*"
    assert "deployments/facets/ctx/dwdp8.toml" not in p.files


def test_the_reference_baseline_is_the_gates_identity():
    with open(os.path.join(REPO, "scripts", "gate.sh")) as f:
        ident = re.search(r'IDENT="([^"]*)"', f.read()).group(1).split()
    assert Resolver().resolve(REF).baseline["sim"].split() == ident


def test_the_references_name_the_workloads_priors():
    """The simulator references pass the workload's priors by name (scripts/gate.sh IDENT and IDENT_DWDP,
    atrium/sim/synth.py FIXTURE_REFS): the values of its profile, which tests/priors.py gives the tests."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.config import PRIORS, PolicyConfig, field_value
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.profiles.load import facet
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.sim.synth import FIXTURE_REFS

    with open(os.path.join(REPO, "scripts", "gate.sh")) as f:
        gate = f.read()
    w = facet("workload", "test")
    want = {k: v for names in PRIORS.values() for k, v in w.space("policy").items() if k in names}
    assert set(want) == {n for names in PRIORS.values() for n in names}, "the profile sets every prior"
    refs = {"IDENT": re.search(r'IDENT="([^"]*)"', gate).group(1), **FIXTURE_REFS}
    refs["IDENT_DWDP"] = re.search(r'IDENT_DWDP="([^"]*)"', gate).group(1)
    pc = PolicyConfig()
    for name, args in refs.items():
        kv = dict(a.split("=", 1) for a in args.split() if "=" in a and not a.startswith("$"))
        if name != "IDENT_DWDP":  # (it extends IDENT)
            # the priors of the features the reference turns on (the full-attention reference turns none on)
            need = {n for f, names in PRIORS.items() if kv.get(f) in ("1", "true", "True") for n in names}
            assert {k: field_value(pc, k, kv[k]) for k in need} == {k: field_value(pc, k, want[k]) for k in need}
            assert need or name == "fa", name
        if kv.get("dedupe") == "1":
            assert float(kv["dedupe_min_tok"]) == w.space("service")["dedupe_min_tokens"], name


def test_layout_family_and_rules_apply_in_order_with_provenance():
    r = Resolver()
    p = r.resolve(DWDP16)
    pool = p.values["policy.ctx_pool"]
    assert pool.via == "facet ctx dwdp*" and pool.source.startswith("deployments/facets/ctx/dwdp.toml:"), \
        "the layout family's facet (a wildcard)"
    reserve = p.values["ctx.rank.TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB"]
    assert reserve.value == 64 and reserve.via == "rule trtllm/*/gb300-nvl72/dwdp*/*/*"
    text = "\n".join(r.explain(DWDP16))
    assert re.search(r"nvlink_peer_read = 829 GB/s .*deployments/facets/system/gb300-nvl72\.toml:\d+", text)
    assert re.search(r"ctx\.rank\.TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB +64 +<- deployments/rules/", text)
    assert re.search(r"policy\.fork_prior +\[0\.5, 0\.5, 0\.5, 0\.5\] +<- deployments/facets/workload/test", text)


def test_ownership(tmp_path):
    """A facet sets only what its dimension owns; a rule only what a dimension it fixes owns; a key anything."""
    bad = tree(tmp_path, minimal(**{"facets/model/m.toml": '\n[set.path]\nnvl_read = 1e9\n'}))
    errs = Resolver(bad).validate()
    assert any("path.nvl_read is owned by system" in e and "facets/model/m.toml:3" in e for e in errs), errs
    rule = tree(tmp_path / "b",
                minimal(**{"rules/x.toml": 'match = "e/*/s/dep4/*/*"\n[set.policy]\ngen_offer = 1.0\n'}))
    assert any("owned by gen" in e for e in Resolver(rule).validate())
    key = tree(tmp_path / "c", minimal(**{"keys/e/m/s/dep4/dep16/w/profile.toml":
                                          'key = "e/m/s/dep4/dep16/w"\nstatus = "experimental"\n'
                                          '[set.path]\nnvl_read = 1e9\n[set.policy]\ngen_offer = 1.0\n'}))
    assert Resolver(key).validate() == []


def test_names_and_values_are_checked(tmp_path):
    files = minimal(**{"facets/workload/w.toml": '[set.policy]\nno_such_field = 1\nladder = 3\nkind = "x"\n'
                                                 '[set.ctx.rank]\nTRTLLM_ATRIUM_NO_SUCH = 1\n'})
    errs = "\n".join(Resolver(tree(tmp_path, files)).validate())
    assert "not a PolicyConfig field" in errs and "ladder: 3 is not a bool" in errs
    assert "policy.kind: never in a profile (simulator only)" in errs
    assert "TRTLLM_ATRIUM_NO_SUCH is not an atrium variable" in errs


def test_rules_of_equal_specificity_must_agree(tmp_path):
    name = "ctx.rank.TRTLLM_ATRIUM_CHECKSUM"  # owned by the engine, which both rules fix
    files = minimal(**{"rules/a.toml": 'match = "e/*/s/*/*/*"\n[set.ctx.rank]\nTRTLLM_ATRIUM_CHECKSUM = 1\n',
                       "rules/b.toml": 'match = "e/m/*/*/*/*"\n[set.ctx.rank]\nTRTLLM_ATRIUM_CHECKSUM = 64\n'})
    with pytest.raises(ValueError, match="equal specificity"):
        Resolver(tree(tmp_path, files)).resolve("e/m/s/dep4/dep16/w")
    files["rules/b.toml"] = 'match = "e/m/s/*/*/*"\n[set.ctx.rank]\nTRTLLM_ATRIUM_CHECKSUM = 64\n'  # more specific
    v = Resolver(tree(tmp_path / "b", files)).resolve("e/m/s/dep4/dep16/w").values[name]
    assert v.value == 64 and v.replaced[0][0] == 1 and "rules/a.toml" in v.replaced[0][1], "the more specific wins"


def test_inheritance(tmp_path):
    base = 'key = "e/m/s/dep4/dep16/w"\nstatus = "maintained"\n[set.path]\nnic = 1e9\nnvl_read = 1e9\n' \
           '[baseline]\nsim = "seed=1"\n'
    child = ('key = "e/m/s/dep8/dep16/w"\nstatus = "experimental"\ninherits = "e/m/s/dep4/dep16/w"\n'
             '[set.path]\nnic = 2e9\n')
    files = minimal(**{"facets/ctx/dep8.toml": "", "keys/e/m/s/dep4/dep16/w/profile.toml": base,
                       "keys/e/m/s/dep8/dep16/w/profile.toml": child})
    r = Resolver(tree(tmp_path, files))
    p = r.resolve("e/m/s/dep8/dep16/w")
    assert p.values["path.nic"].value == 2e9 and p.values["path.nic"].via == "key"
    assert p.values["path.nvl_read"].via == "inherits e/m/s/dep4/dep16/w"
    assert {str(k) for k in r.affected(["deployments/keys/e/m/s/dep4/dep16/w/profile.toml"])} == {
        "e/m/s/dep4/dep16/w", "e/m/s/dep8/dep16/w"}, "a parent's change reaches its children"
    files["keys/e/m/s/dep4/dep16/w/profile.toml"] = base.replace(
        'status = "maintained"', 'status = "maintained"\ninherits = "e/m/s/dep8/dep16/w"')
    with pytest.raises(ValueError, match="cycle"):
        Resolver(tree(tmp_path / "b", files)).resolve("e/m/s/dep8/dep16/w")


def test_affected():
    r = Resolver()
    every = set(r.keys())
    dwdp = {k for k in every if k.ctx.startswith("dwdp")}
    assert r.affected(["deployments/facets/ctx/dwdp16.toml"]) == {Key.parse(DWDP16)}
    assert r.affected(["deployments/facets/ctx/dwdp.toml"]) == dwdp, "a family facet reaches every size"
    assert r.affected(["deployments/rules/trtllm-gb300-dwdp-ctx.toml"]) == dwdp
    assert r.affected(["deployments/facets/gen/dep16.toml"]) == every
    assert r.affected(["atrium/core/directory.py"]) == every, "shared code: every key"


def test_cli(capfd):
    assert main(["validate"]) == 0
    assert main(["explain", REF]) == 0
    out = capfd.readouterr().out
    assert f"key {REF} (maintained)" in out and "path.nvl_read" in out


def test_only_the_loaders_callers_read_a_profile():
    """Outside the package only the service's settings (--profile) and the simulator's run (profile=, workload=)
    import it, and only inside the function that applies a profile: without one, no process reads the files. The key
    space (profiles/key.py: a key, a silicon profile's key) and the names a profile may set (profiles/names.py, which
    the capability manifest and the silicon regime read) read no profile and may be imported anywhere."""
    pat = re.compile(r"^\s*(from\s+atrium(\.\w+)*\s+import\s+.*\bprofiles\b"
                     r"|from\s+(atrium|\.\.)\.?profiles(?!\.(key|names)\b)|import\s+atrium\.profiles)", re.M)
    callers = {os.path.join("atrium", "service", "settings.py"), os.path.join("atrium", "sim", "run.py")}
    for d, _dirs, files in os.walk(os.path.join(REPO, "atrium")):
        if os.path.basename(d) == "profiles":
            continue
        for f in files:
            if f.endswith(".py"):
                rel = os.path.relpath(os.path.join(d, f), REPO)
                with open(os.path.join(d, f)) as fh:
                    found = [m.group(0) for m in pat.finditer(fh.read())]
                if rel in callers:
                    assert found and all(x.startswith("    ") for x in found), (rel, found)
                else:
                    assert not found, (rel, found)


def test_a_package_alone_reads_the_deployments_folder_named_by_the_environment(tmp_path, monkeypatch):
    """Without ATRIUM_DEPLOYMENTS the package's own folder (deployments/ beside it) is read: facets and rules, no
    workload facet and no key. ATRIUM_DEPLOYMENTS names another folder; a folder that does not exist is an error naming
    the variable, not an empty profile."""
    import shutil

    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.profiles import resolve as RS

    monkeypatch.delenv(RS.DEPLOYMENTS_ENV, raising=False)
    assert RS.default_root() == os.path.join(RS.REPO, "deployments")
    shipped = tmp_path / "shipped"
    shutil.copytree(os.path.join(RS.REPO, "deployments"), shipped)
    monkeypatch.setenv(RS.DEPLOYMENTS_ENV, str(shipped))
    r = Resolver()
    assert r.root == str(shipped) and r.validate() == []
    values = lambda res: {n: v.value for n, v in res.facet_values("system", "gb300-nvl72").items()}  # noqa: E731
    assert values(r) == values(Resolver(os.path.join(RS.REPO, "deployments")))
    pkg = Resolver(os.path.join(RS.REPO, "deployments"))
    assert pkg.keys() == [] and not [v for d, v in pkg.facets if d == "workload"], "no workload's values ship"
    monkeypatch.setenv(RS.DEPLOYMENTS_ENV, str(tmp_path / "missing"))
    errs = Resolver().validate()
    assert errs and RS.DEPLOYMENTS_ENV in errs[0] and "no deployments folder" in errs[0]
