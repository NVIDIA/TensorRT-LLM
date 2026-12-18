#!/usr/bin/env python3
"""Message replay: does a change alter what the directory service says on the engine-side flows, in any class?

    python3 tests/replay/replay_check.py BASE_TREE BRANCH_TREE [--work DIR] [--jobs N] [--timeout S] [--dump]
                                         [--filemap DIR] [--sets dep,dwdp-ctx,...] [--range BASE_REV..HEAD_REV]

The scenarios are grouped in sets, one per capability class the gate models, plus the opt-in switches on alone
(SETS below). A set runs scenario modules, each with an environment of its own: every
TRTLLM_ATRIUM_* variable of the caller's environment is dropped first, so a pass sees exactly its set's. Every
scenario (each test function of a module in a fresh process, every parametrized case of it) runs with a deterministic
clock (DET_CLOCK=1: every clock read advances 1 ms) twice on the base tree and once on the branch tree;
replay_service.py hashes the service's input and output messages per scenario. Pass: at least one scenario is
repeatable on the base, every scenario repeatable on the base is byte-identical on the branch, or is a difference
the branch declares by design, and no scenario ends with an exception: it ran only part of its flow, so its test
function fails that pass (ended_early). On the branch this is never accepted; on the base only for a scenario whose
difference the branch declares by name (the commit that makes it run to its end). A test function pytest skips (a
skip mark, or a skipif mark whose condition holds: an opt-in check) is no scenario, and the opt-in of the wall-clock
checks (ATRIUM_PERF_TESTS) is dropped from a pass's environment. A module the base tree does not have yet is skipped (reported); a module that
moved is found in each tree at its own path (MOVED). Needs msgpack on the path (as the test suite).

Differences by design: a commit that changes the service's messages on purpose (a removed switch, a renamed field)
lists each scenario it changes in the branch tree's tests/replay/accepted.toml, with the cause:

    [[difference]]
    scenarios = ["dep:test_trtllm_flow:test_forecast_green_line_and_core_switches*"]   # set:label:scenario, globs
    cause = "the forecast green line is removed"

A listed scenario that differs, or whose test function the branch no longer has, is reported as accepted; a listed
pattern that matches nothing fails the run (stale), so the commit after it empties the list. Everything else must be
identical, as before. A pattern of stars alone (a whole-run entry: it names no scenario) declares a change of encoding
only: a scenario it alone accepts must keep its message count.

A range of commits (``--range BASE_REV..HEAD_REV``, the trees being those two revisions, as before a merge): each
commit's gate compared it with its parent only, so the range's differences are proven by attribution. Every scenario
that differs between the two trees (or whose test function HEAD no longer has) must match the declared entry of a
commit of the range, a named one first (a whole-run entry only keeps its message-count rule), and every commit of the
range must carry a passing gate of its own tree (scripts/attest.py check-range). The report lists each entry with
the scenarios attributed to it, the scenarios new in HEAD (not compared), and the unattributed ones; any unattributed
difference, a scenario that ends with an exception (on the base: unless a named entry explains its difference), or
a commit without its gate, fails the run.

Exit status: 0 pass; 1 a scenario differs, a pass produced no result for a test function or ended one of its
scenarios with an exception, an accepted pattern is stale, or nothing was compared
("0 scenarios" is a failed run, never a pass); 2 bad arguments. One line per set, then the summary, the last line:
``replay: N scenarios, R repeatable on the base (M messages), branch identical on I; differs [...]; ...; accepted
[...]; stale [...]``.
A difference is either a behaviour change or an extra clock read on an engine-side path: --dump writes every
scenario's messages and prints where the first differing scenario first differs, to tell which. --filemap DIR
records, for every test function, the files of BASE_TREE its first base pass depended on (scripts/filemap.py): the
scope report's map of what the replay runs. A pass without a result keeps WORK/<pass>.<set>.<label>.<function>.err:
how its process ended (its exit status, or the signal that ended it: a process killed from outside, or crashed in
native code, leaves nothing of its own on stderr), then its stderr.
"""
import argparse
import concurrent.futures as cf
import fnmatch
import json
import os
import re
import signal
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SERVICE = os.path.join(HERE, "replay_service.py")
FILEMAP = os.path.join(os.path.dirname(os.path.dirname(HERE)), "scripts", "filemap.py")
PASSES = (("base1", 0), ("base2", 0), ("branch", 1))
FLOW = "tests/test_trtllm_flow.py"
#: a scenario module's earlier path -> its path now: the base tree runs the module at its own path
MOVED = {"tests/test_trtllm_local_reclaim.py": "tests/adapters/trtllm/test_trtllm_local_reclaim.py",
         "tests/test_gen_none.py": "tests/service/test_gen_none.py",
         "tests/test_unified_host.py": "tests/adapters/trtllm/test_unified_host.py",
         "tests/test_trtllm_land_at_enqueue.py": "tests/adapters/trtllm/test_trtllm_land_at_enqueue.py",
         "tests/test_trtllm_release_at_last_use.py": "tests/adapters/trtllm/test_trtllm_release_at_last_use.py",
         "tests/test_service_instance.py": "tests/service/test_service_instance.py"}
#: the branch tree's declared differences by design (see above)
ACCEPTED = os.path.join("tests", "replay", "accepted.toml")
#: a DWDP context server's settings (class C2): one chunk of 16,384 tokens and its claim reserve,
#: land at enqueue and release at last use on
C2_ENV = {"TRTLLM_ATRIUM_CHUNK_TOKENS": "16384", "TRTLLM_ATRIUM_CTX_CLAIM_RESERVE_TOKENS": "32768",
          "TRTLLM_ATRIUM_STAGE_GIB": "50", "TRTLLM_ATRIUM_RELEASE_AT_LAST_USE": "1"}
#: (set, ((scenario module, its environment), ...)): a set per capability class the gate models, and opt-in switches
#: on alone. A new opt-in switch adds a row to switches-on with a module whose scenarios it changes: a row that
#: changes no scenario of its module (compare its hashes with the module's default run) is inert and only costs time;
#: a switch no set turns on says why in NOT_REPLAYED (tests/contract/test_extension_points.py checks both).
SETS = (
    ("dep", ((FLOW, {}), ("tests/adapters/trtllm/test_trtllm_local_reclaim.py", {}),
             ("tests/service/test_gen_none.py", {}), ("tests/adapters/trtllm/test_unified_host.py", {}),
             ("tests/contract/test_hung_transfers_dep.py", {}),
             ("tests/adapters/trtllm/test_trtllm_land_admit.py", {}),
             ("tests/adapters/trtllm/test_trtllm_land_snaps.py", {}),
             ("tests/adapters/trtllm/test_trtllm_land_offered.py", {}))),
    ("dwdp-ctx", ((FLOW, C2_ENV), ("tests/contract/test_single_gpu_servers.py", {}),
                  ("tests/adapters/trtllm/test_trtllm_land_at_enqueue.py", {}),
                  ("tests/adapters/trtllm/test_trtllm_release_at_last_use.py", {}),
                  ("tests/contract/test_hung_transfers_dwdp.py", C2_ENV))),
    ("tep-gen", (("tests/contract/test_tep_member.py", {}), ("tests/service/test_service_instance.py", {}))),
    ("tep-ctx", (("tests/contract/test_tep_ctx.py", {}), ("tests/contract/test_tep_ctx_verdicts.py", {}))),
    ("switches-on", ((FLOW, {"TRTLLM_ATRIUM_RELEASE_AT_LAST_USE": "1"}), (FLOW, {"TRTLLM_ATRIUM_OWNER_BOOT": "1"}),
                     (FLOW, {"TRTLLM_ATRIUM_EXPORT_EPOCH": "1"}),
                     ("tests/contract/test_tep_ctx.py", {"TRTLLM_ATRIUM_OWNER_BOOT": "1"}),
                     ("tests/contract/test_tep_ctx.py", {"TRTLLM_ATRIUM_LAND_OWED_HORIZON": "1"}),
                     (FLOW, {"TRTLLM_ATRIUM_LAND_BACKFILL": "1"}),
                     ("tests/adapters/trtllm/test_trtllm_land_admit.py", {"TRTLLM_ATRIUM_LAND_BALANCE": "1"}),
                     ("tests/adapters/trtllm/test_trtllm_land_admit.py", {"TRTLLM_ATRIUM_LAND_BACKFILL": "1"}),
                     (FLOW, {"TRTLLM_ATRIUM_LAND_RECLAIMABLE": "1"}),
                     ("tests/adapters/trtllm/test_trtllm_land_snaps.py", {"TRTLLM_ATRIUM_LAND_RECLAIMABLE": "1"}),
                     ("tests/adapters/trtllm/test_trtllm_land_offered.py", {"TRTLLM_ATRIUM_LAND_RECLAIM_OFFERED": "1"}),
                     ("tests/contract/test_tep_ctx.py", {"ATRIUM_TP_CTX_FLOW_SETS": "planned_apart"}),
                     # (a budget of about two land verdicts a payload: the concurrent turns' bursts spread)
                     ("tests/contract/test_tep_ctx.py", {"TRTLLM_ATRIUM_LOCKSTEP_PAYLOAD_BYTES": "256"}),
                     ("tests/adapters/sglang/test_sglang_flow.py", {"ATRIUM_SGL_EXPORT_EPOCH": "1"}),
                     # prefix streaming: fake ctx ranks and gens that declare prefix_release and gen_prefix_landing
                     ("tests/service/test_prefix_stream.py", {}),
                     # (a failed landing's grant and record while the router's retry may still come)
                     ("tests/service/test_prefix_stream_retry.py", {}),
                     # and TensorRT-LLM ranks over the engine's faked seams (each scenario attaches its mode)
                     ("tests/adapters/trtllm/test_trtllm_prefix_stream.py", {}),
                     # with ctx push on the context ranks whose engine tells each release, and its own scenarios
                     ("tests/adapters/trtllm/test_trtllm_prefix_stream.py", {"TRTLLM_ATRIUM_PREFIX_CTX_PUSH": "1"}),
                     ("tests/adapters/trtllm/test_trtllm_prefix_push.py", {}),
                     # the landing's deadline at an online quantile: its scenarios off and on
                     ("tests/adapters/trtllm/test_trtllm_land_deadline.py", {}),
                     ("tests/adapters/trtllm/test_trtllm_land_deadline.py", {"TRTLLM_ATRIUM_GEN_LAND_ETA_Q": "0.99"}))),
    # SGLang's classes (S1 a prefill server of pipeline stages, S2 attention-DP decode ranks): its rank agent against
    # the real service with fake engines (the adapter's contract topology), with the service's defaults and with the
    # settings S1 and S2 deploy with (test_sglang_flow.DEPLOYED: the engine switches of its command)
    ("sglang", (("tests/adapters/sglang/test_sglang_flow.py", {}),)),
    ("sglang-deployed", (("tests/adapters/sglang/test_sglang_flow.py", {"ATRIUM_SGL_FLOW_SETS": "deployed"}),)),
    ("sglang-heads", (("tests/adapters/sglang/test_sglang_flow.py", {"ATRIUM_SGL_TP_CTX": "1"}),)),
)
#: a core switch made for another engine (atrium/core/config.py ENGINE_SWITCHES)
_OTHER_ENGINE = ("a core switch made for another engine: no class these flows run turns it on (atrium/core/config.py "
                 "ENGINE_SWITCHES); core unit tests run it on")
#: a core switch made for another engine that SGLang's classes deploy with
_SGLANG_DEPLOYED = ("turned on by the sglang-deployed set (S1 and S2's service settings, test_sglang_flow.DEPLOYED); "
                    "no TensorRT-LLM class turns it on")
#: what a participant declares (atrium/service/protocol.py DECLARED), which no TensorRT-LLM rank does
_DECLARED = ("a fact or a field no TensorRT-LLM rank sends (atrium/service/protocol.py DECLARED): the service's "
             "tests with fake participants (tests/service) run it")
#: opt-in switches (caps.SWITCHES, and the core's ENGINE_SWITCHES) and declared facts no set turns on, and why
NOT_REPLAYED = {
    **{key: "the sglang-heads set enables it through private head-sliced member facts; core tests isolate it"
       for key in ("ctx_private_host", "ctx_finish_spill", "ctx_spill_retry")},
    "TRTLLM_ATRIUM_CTX_DEMAND_S": "its scenarios take pytest fixtures: none is replayable yet",
    "TRTLLM_ATRIUM_LAND_WALL_HORIZON": ("until a rank measured a busy second its horizon is the former one (its prior), "
                                        "and the replay's scenarios measure none: unit tests "
                                        "(tests/adapters/trtllm/test_trtllm_land_admit.py)"),
    "TRTLLM_ATRIUM_HOST_UNIFIED": "the dep set's tests/adapters/trtllm/test_unified_host.py builds unified host arenas directly",
    "TRTLLM_ATRIUM_PREFREE_READY": "it engages on a KV manager that counts its ready free slots; the fake one does not",
    "TRTLLM_ATRIUM_LAND_STREAM_PRIORITY": "a CUDA stream priority: the fake engine's streams run in order",
    "TRTLLM_ATRIUM_LAND_RESERVE": "it reserves pages of KVCM v2 pools the fake engine stands in for (unit tests: "
                                  "tests/adapters/trtllm/test_trtllm_land_reserve.py)",
    "ATRIUM_SGL_P_HBM": "the prefill hooks keep the holds; their scenarios take pytest fixtures "
                        "(tests/adapters/sglang/test_sglang_prefill_*.py); the sglang set runs the rank agent alone",
    "ATRIUM_SGL_P_RETAIN": "a prefill hook's choice (the tree keeps finished prompts): unit tests with the hooks",
    "ATRIUM_SGL_GATE_WAIT_MS": "the prefill gate's wait on the scheduler thread: unit tests (LinkerCore)",
    "ATRIUM_SGL_NIC_POSTERS": "reads posted on several NIXL agents: the same reads, no message (unit tests)",
    "ATRIUM_SGL_HOST_COPY_GATHER": "a demotion's bytes through the page gather: the same moves, no message (unit tests)",
    "ATRIUM_SGL_ARENA_ALLOC": "how a decode rank allocates its arena's memory: no message",
    "ATRIUM_SGL_NIC_RAILS": "a decode rank's second NIXL agent (a second metadata in its hello's nic): unit tests",
    "ATRIUM_SGL_NIC_WRITE_AGENT": "a NIXL agent of its own for a decode rank's writes: no message",
    "gen_reads_rest_only": _OTHER_ENGINE,
    "load_moving_source": _SGLANG_DEPLOYED,
    "move_leased": _SGLANG_DEPLOYED,
    "evict_hint": _OTHER_ENGINE,
    "evict_global": _SGLANG_DEPLOYED,
    "flip_at_finish": _SGLANG_DEPLOYED,
    "flip_anywhere": _SGLANG_DEPLOYED,
    "flip_leased": _OTHER_ENGINE,
    "gen_demote_targets": _SGLANG_DEPLOYED,
    "lost_main_handover": _OTHER_ENGINE,
    "ctx_private_copies": _OTHER_ENGINE,
    "ctx_resident": _OTHER_ENGINE,
    **{name: _DECLARED for name in ("ready_boot", "private_copies", "own_arena_only", "plan_void", "long_queues",
                                    "plan_replace", "retracts", "arena_regions", "no_gpus", "slices",
                                    "moves_survive_degrade", "carrying", "keep", "joined", "host_mirror")},
    **{name: ("the switches-on set's TensorRT-LLM flows with TRTLLM_ATRIUM_EXPORT_EPOCH=1 and SGLang flows with "
              "ATRIUM_SGL_EXPORT_EPOCH=1 declare it (their hellos, reports and grants carry epochs); every other set "
              "runs it off") for name in ("export_epoch", "read_epoch")},
    "owner_boot": ("the switches-on set's TensorRT-LLM flows with TRTLLM_ATRIUM_OWNER_BOOT=1 declare it (their READY, "
                   "PEER_EXPORT and grants carry the owners' boots); every other set runs it off"),
    "snap_offer": ("the switches-on set's TensorRT-LLM flows with TRTLLM_ATRIUM_LAND_RECLAIMABLE=1 declare it (their ctx "
                   "ranks take the offer of their superseded snapshots); every other set runs it off"),
    "plan_id": ("the tep-ctx set's attention-TP context members declare it (their PLANs and LANDEDs name the plan); "
                "no rank of another set does"),
    "prefix_release": ("the switches-on set's fake ranks (tests/service/test_prefix_stream.py) and TensorRT-LLM context "
                       "ranks over the engine's faked seams (tests/adapters/trtllm/test_trtllm_prefix_stream.py) "
                       "declare it; every other set runs it off"),
    "gen_prefix_landing": ("the switches-on set's fake ranks (tests/service/test_prefix_stream.py) and TensorRT-LLM "
                           "generation ranks over the engine's faked seams "
                           "(tests/adapters/trtllm/test_trtllm_prefix_stream.py) declare it; every other set runs it "
                           "off"),
    **{name: ("a generation rank that lands prefixes declares it in its hello's platform: the switches-on set's fake "
              "ranks (tests/service/test_prefix_stream.py) and TensorRT-LLM generation ranks of a named server over "
              "the engine's faked seams (tests/adapters/trtllm/test_trtllm_prefix_stream.py); every other set runs "
              "without it") for name in ("server", "adp_rank")},
    "stage_ctx_push": ("the switches-on set's TensorRT-LLM context ranks over the engine's faked seams with "
                       "TRTLLM_ATRIUM_PREFIX_CTX_PUSH=1 (tests/adapters/trtllm/test_trtllm_prefix_stream.py) and its fake "
                       "ctx ranks (tests/service/test_prefix_stream.py) declare it; every other set runs it off"),
    "host_addrs": ("a rank that streams prefixes (prefix_release, gen_prefix_landing) declares it in its hello's "
                   "platform: TensorRT-LLM ranks over the engine's faked seams "
                   "(tests/adapters/trtllm/test_trtllm_prefix_stream.py) and the switches-on set's fake gens that name "
                   "their node by its addresses (tests/service/test_prefix_stream.py); every other set runs without "
                   "it"),
    **{name: ("it engages only with the engine's prefix-streaming seams: the switches-on set's scenarios over the "
              "faked seams attach it, each with its setting (tests/adapters/trtllm/test_trtllm_prefix_stream.py)")
       for name in ("TRTLLM_ATRIUM_PREFIX_RELEASE", "TRTLLM_ATRIUM_GEN_LANDING")},
    **{name: ("host daemons that lend their arenas (a memfd and a socket each, tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.hostd --shared) and ranks that "
              "map them (TRTLLM_ATRIUM_HOSTD_SHARED=1, CUDA's side faked) run in unit tests against the real service "
              "(tests/adapters/trtllm/test_trtllm_hostd_shared.py, tests/service/test_service_hostd_lend.py); no set's "
              "harness runs a host daemon that lends, every set runs without it")
       for name in ("TRTLLM_ATRIUM_HOSTD_SHARED", "hostd_shared", "maps_hostd_shared")},
    "TRTLLM_ATRIUM_TP_CTX": "the tep-ctx set's scenarios build attention-TP context instances directly "
                            "(tests/contract/tp_ctx_harness.py)",
    "TRTLLM_ATRIUM_TP_CTX_WIN_CLAIM": "its claims are paced by the clock (one per TRTLLM_ATRIUM_TP_CTX_WIN_CLAIM_S); "
                                      "contract tests set it on the members (tests/contract/test_tep_ctx.py)",
    "TRTLLM_ATRIUM_TP_CTX_EARLY_MAX": "contract tests set it on the leader (tests/contract/test_tep_ctx.py)",
}


def resolve(tree, module):
    """Where ``module`` (a path of SETS) is in ``tree``: that path, or an earlier path it moved from (MOVED), or None."""
    if os.path.isfile(os.path.join(tree, module)):
        return module
    return next((old for old, new in MOVED.items() if new == module and os.path.isfile(os.path.join(tree, old))), None)


def scenario_functions(tree, module=FLOW):
    """The test functions of one of a tree's scenario modules, in file order."""
    with open(os.path.join(tree, resolve(tree, module) or module)) as f:
        return re.findall(r"^def (test_[a-z0-9_]+)", f.read(), re.M)


def accepted_patterns(tree):
    """[(pattern, cause)] the tree declares in tests/replay/accepted.toml (none without the file)."""
    path = os.path.join(tree, ACCEPTED)
    if not os.path.isfile(path):
        return []
    try:
        import tomllib
    except ImportError:  # (Python < 3.11)
        import tomli as tomllib
    with open(path, "rb") as f:
        data = tomllib.load(f)
    return [(pat, d.get("cause", "")) for d in data.get("difference", []) for pat in d.get("scenarios", [])]


def whole(pattern):
    """A whole-run entry: a pattern of stars alone, which names no scenario (a change of encoding only)."""
    return set(pattern) <= {"*"}


def _count_kept(k, counts):
    """Whether scenario k keeps its message count (counts {scenario: (base, branch)}; None: not checked)."""
    if counts is None:
        return True
    b, c = counts.get(k, (None, None))
    return b is not None and b == c


def accept(differs, failed, patterns, counts=None):
    """(differs, failed, accepted, stale): the differing scenarios and the branch's failed test functions that no
    pattern declares, the declared ones, and the patterns that match nothing. A failed base pass is never accepted. A
    whole-run pattern accepts a scenario only when it keeps its message count (counts {scenario: (base, branch)})."""
    import fnmatch

    def key(f):  # "branch:set.label.fn" -> "set:label:fn" (the label may hold dots: split the set and the function)
        tag, _, ref = f.partition(":")
        sname, _, rest = ref.partition(".")
        label, _, fn = rest.rpartition(".")
        return tag, f"{sname}:{label}:{fn}"

    hit = set()

    def declared(k):
        m = [p for p, _ in patterns if fnmatch.fnmatchcase(k, p)]
        if m and all(whole(p) for p in m) and not _count_kept(k, counts):
            return False  # (an encoding change keeps every message: this scenario needs an entry that names it)
        hit.update(m)
        return bool(m)

    acc = [k for k in differs if declared(k)]
    acc += [k for t, k in map(key, failed) if t == "branch" and declared(k) and k not in acc]
    keep_d = [k for k in differs if k not in acc]
    keep_f = [f for f in failed if not (key(f)[0] == "branch" and key(f)[1] in acc)]
    stale = [p for p, _ in patterns if p not in hit]
    return keep_d, keep_f, sorted(acc), stale


def _git(repo, *args):
    env = {k: v for k, v in os.environ.items() if k not in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE")}
    return subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True, env=env)


def range_entries(repo, rev_range):
    """(commits, entries) of a commit range, oldest first along first parents: commits [(hash, subject)], entries
    [(hash, subject, pattern, cause)] each commit's tests/replay/accepted.toml declares."""
    try:
        import tomllib
    except ImportError:  # (Python < 3.11)
        import tomli as tomllib
    p = _git(repo, "rev-list", "--reverse", "--first-parent", "--format=%H %s", "--no-commit-header", rev_range)
    if p.returncode != 0:
        raise SystemExit(f"replay: {rev_range}: {p.stderr.strip()}")
    commits = [tuple(ln.split(" ", 1)) for ln in p.stdout.splitlines() if ln.strip()]
    entries = []
    for h, subj in commits:
        f = _git(repo, "show", f"{h}:{ACCEPTED}")
        if f.returncode != 0:
            continue
        data = tomllib.loads(f.stdout)
        entries += [(h, subj, pat, d.get("cause", "")) for d in data.get("difference", [])
                    for pat in d.get("scenarios", [])]
    return commits, entries


def attribute(differs, entries, counts):
    """({scenario: [(hash, pattern)]}, {scenario: why}): each differing scenario's declared entries (the named ones;
    a whole-run entry only when no named one matches, and only for a scenario that keeps its message count), and the
    scenarios no entry explains."""
    import fnmatch

    got, why = {}, {}
    for k in differs:
        m = [(h, p) for h, _, p, _ in entries if fnmatch.fnmatchcase(k, p)]
        named = [x for x in m if not whole(x[1])]
        if named:
            got[k] = named
        elif m and _count_kept(k, counts):
            got[k] = m
        elif m:
            b, c = counts.get(k, (None, None))
            why[k] = f"only a whole-run entry matches, and its message count changed ({b} -> {c})"
        else:
            why[k] = "no entry of the range declares it"
    return got, why


def _set_rows(base, sets):
    """(rows of the base tree's SETS that this tree's SETS do not have, rows this tree's SETS add): (set, module,
    environment), a moved module under its new path."""
    import importlib.util

    def rows(sets_):
        out = set()
        for name, mods in sets_:
            if sets and name not in sets:
                continue
            for module, env in mods:
                module = MOVED.get(module, module)
                tag = ",".join(f"{k}={v}" for k, v in sorted(env.items()))
                out.add(f"{name}:{module}" + (f"[{tag}]" if tag else ""))
        return out

    spec = importlib.util.spec_from_file_location("replay_check_base", os.path.join(base, "tests", "replay",
                                                                                     "replay_check.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    old, cur = rows(mod.SETS), rows(SETS)
    return sorted(old - cur), sorted(cur - old)


def range_report(base, branch, rev_range, results, failed, todo, sets):
    """The range's attribution (printed); its exit status."""
    commits, entries = range_entries(branch, rev_range)
    s = compare(results["base1"], results["base2"], results["branch"])
    gone = sorted({f"{sn}:{lab}:{fn}" for t, ref in (x.split(":", 1) for x in failed) if t == "branch"
                   for sn, rest in [ref.split(".", 1)] for lab, fn in [rest.rsplit(".", 1)]})
    base_failed = sorted(x for x in failed if not x.startswith("branch:"))
    counts = {k: (results["base1"][k][0], results["branch"].get(k, (None,))[0]) for k in s["differs"]}
    differ = sorted(set(s["differs"]) | set(gone))  # (a removed test function: its scenarios and the function)
    got, why = attribute(differ, entries, counts)
    early = ended_early(results, {k for k, ms in got.items() if any(not whole(p) for _, p in ms)})
    # new in HEAD, not compared: test functions only HEAD has, and scenarios HEAD replays that the base could not call
    new_units, _ = units(branch, sets)
    have = {(u[0], u[3], u[4]) for u in todo}
    new = sorted({f"{u[0]}:{u[3]}:{u[4]}" for u in new_units if (u[0], u[3], u[4]) not in have}
                 | {k for k in results["branch"] if k not in results["base1"]})
    dropped, added = _set_rows(base, sets)
    att = subprocess.run([sys.executable, os.path.join(branch, "scripts", "attest.py"), "check-range", rev_range],
                         cwd=branch, capture_output=True, text=True,
                         env={k: v for k, v in os.environ.items() if k not in ("GIT_DIR", "GIT_WORK_TREE")})
    att_line = (att.stdout.strip().splitlines() or ["(no output)"])[-1]
    by_entry = {}
    for k, ms in got.items():
        for h, p in ms:
            by_entry.setdefault((h, p), []).append(k)
    print(f"replay range {rev_range}: {len(commits)} commits, {len({e[0] for e in entries})} declare differences "
          f"({len(entries)} entries)")
    for h, subj, p, cause in entries:
        ks = by_entry.get((h, p), [])
        kept = sum(1 for k in ks if _count_kept(k, counts))
        print(f"  {h[:10]} {subj[:70]}")
        print(f"      {p}: {len(ks)} scenarios ({kept} keep their message count); {cause}")
    print(f"replay range: unattributed {sorted(why.items())}")
    print(f"replay range: new in HEAD (not compared) {len(new)} {new}")
    print(f"replay range: set rows of the base that HEAD's sets no longer have (not run) {dropped}; rows new in HEAD "
          f"{added}")
    print(f"replay range: attestation: {att_line}")
    print(f"replay range: ended with an exception {early}")
    print(f"replay range: {s['scenarios']} scenarios, {s['repeatable']} repeatable on the base ({s['messages']} "
          f"messages), identical on {s['identical']}; differ {len(differ)} ({len(gone)} test functions gone from "
          f"HEAD), attributed {len(got)}, unattributed {len(why)}; new {len(new)}; not repeatable "
          f"{s['not_repeatable']}; failed base "
          f"passes {base_failed}; attestation {'PASS' if att.returncode == 0 else 'FAIL'}")
    return 1 if why or base_failed or early or att.returncode != 0 or not s["repeatable"] else 0


def units(tree, sets=None):
    """(set, module, environment, label, test function) for every scenario of the selected sets, and the modules the
    tree does not have (skipped). The label names a scenario's module, and its environment where one is set."""
    out, missing = [], []
    for name, mods in SETS:
        if sets and name not in sets:
            continue
        for module, env in mods:
            if resolve(tree, module) is None:
                missing.append(f"{name}:{module}")
                continue
            label = os.path.splitext(os.path.basename(module))[0]
            if env and name == "switches-on":
                label += "[" + ",".join(f"{k.replace('TRTLLM_ATRIUM_', '')}={v}" for k, v in sorted(env.items())) + "]"
            out += [(name, module, env, label, fn) for fn in scenario_functions(tree, module)]
    return out, missing


#: the prefixes of the adapters' variables, dropped from the caller's environment before a pass
ADAPTER_VARS = ("TRTLLM_ATRIUM_", "ATRIUM_SGL_")
#: and the opt-in of the wall-clock checks: a pass's clock is no wall clock, so their tests stay skipped
OPT_IN = ("ATRIUM_PERF_TESTS",)


def clean_env(extra):
    """The caller's environment without the adapters' variables (``ADAPTER_VARS``) and ``OPT_IN``, plus ``extra``."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(ADAPTER_VARS) and k not in OPT_IN}
    env.update(extra)
    return env


def run_one(tree, unit, out_dir, tag, timeout, dump=False, filemap=None):
    """One test function of one tree in its own process: {set:label:scenario: [messages, hash]} or None (its stderr
    kept)."""
    sname, module, set_env, label, name = unit
    env = clean_env(dict(set_env, DET_CLOCK="1", REPLAY_MODULE=resolve(tree, module) or module))
    ref = f"{sname}.{label}.{name}"
    if dump:
        env["REPLAY_DUMP"] = os.path.join(out_dir, "dump", tag, sname, label)
    err = os.path.join(out_dir, f"{tag}.{ref}.err")
    try:
        rec = [FILEMAP, "--root", tree, "--out", os.path.join(filemap, f"{ref}.txt"), "--"] if filemap else []
        p = subprocess.run([sys.executable] + rec + [SERVICE, tree, name], capture_output=True, text=True, env=env,
                           timeout=timeout)
    except subprocess.TimeoutExpired:
        with open(err, "w") as f:
            f.write(f"timeout after {timeout} s\n")
        return None
    lines = [ln for ln in p.stdout.splitlines() if ln.strip()]
    if p.returncode != 0 or not lines:
        with open(err, "w") as f:
            f.write(exit_status(p.returncode) + "\n" + p.stderr)
        return None
    with open(os.path.join(out_dir, f"{tag}.{ref}.json"), "w") as f:
        f.write(lines[-1] + "\n")
    return {f"{sname}:{label}:{k}": tuple(v) for k, v in json.loads(lines[-1]).items()}


def exit_status(rc: int) -> str:
    """How a pass's process ended, for its .err: an exit status, or the signal that ended it (rc < 0)."""
    if rc < 0:
        try:
            name = signal.Signals(-rc).name
        except ValueError:
            name = f"signal {-rc}"
        return f"ended by {name} (exit status {rc}): killed from outside or crashed, no stderr of its own"
    return f"exit status {rc}" if rc else "exit status 0 without a result line"


def ended_early(results, fixed=()):
    """The test functions one of whose scenarios ended with an exception in a pass ({pass: {scenario: (messages,
    hash)}}; replay_service.py tags its hash "!"): "pass:set.label.function", as a pass without a result. It ran only
    part of its flow, so its hash compares nothing: the function failed that pass. On the base, a scenario of ``fixed``
    (its difference declared by name: the branch makes it run to its end) is not counted; on the branch, every one."""
    out = set()
    for tag, res in results.items():
        for k, (_n, h) in res.items():
            if "!" in h and (tag == "branch" or k not in fixed):
                sname, label, scen = k.split(":", 2)
                out.add(f"{tag}:{sname}.{label}.{scen.split('[', 1)[0]}")
    return sorted(out)


def compare(base1, base2, branch):
    """Summary of three passes ({scenario: (messages, hash)} each): repeatable base scenarios and which differ."""
    rep = [k for k in base1 if base1.get(k) == base2.get(k)]
    differs = [k for k in rep if branch.get(k) != base1[k]]
    return {"scenarios": len(base1), "repeatable": len(rep), "messages": sum(base1[k][0] for k in rep),
            "identical": len(rep) - len(differs), "differs": differs,
            "not_repeatable": [k for k in base1 if base1.get(k) != base2.get(k)]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base")
    ap.add_argument("branch")
    ap.add_argument("--work", default=None, help="directory for the per-pass results and stderr (default: a temp dir)")
    ap.add_argument("--jobs", type=int, default=None, help="parallel passes (default: half the cores, fewer when the "
                    "machine is loaded; the result does not depend on it)")
    ap.add_argument("--timeout", type=float, default=600.0, help="seconds per test function and pass")
    ap.add_argument("--dump", action="store_true", help="write every scenario's messages (WORK/dump/<pass>/) and show "
                                                        "where the first differing scenario first differs")
    ap.add_argument("--filemap", default=None, help="record the files the first base pass depends on, one file per "
                                                     "test function (scripts/filemap.py)")
    ap.add_argument("--sets", default="", help="the sets to run, comma-separated (default: all of SETS)")
    ap.add_argument("--range", default=None, help="BASE_REV..HEAD_REV: the trees are those revisions; attribute every "
                                                  "difference to a commit's declared entry (see above)")
    a = ap.parse_args(argv)
    if a.jobs is None:
        n = os.cpu_count() or 12
        try:
            free = max(0, int(n - os.getloadavg()[0]))
        except OSError:
            free = n
        a.jobs = max(2, min(n // 2, free))
    base, branch = (os.path.realpath(t) for t in (a.base, a.branch))
    if base == branch:
        print("replay: base and branch are the same tree")
        return 2
    for t in (base, branch):
        if not os.path.isfile(os.path.join(t, "tests", "test_trtllm_flow.py")):
            print(f"replay: {t} has no tests/test_trtllm_flow.py")
            return 2
    work = a.work or tempfile.mkdtemp(prefix="atrium-replay-")
    os.makedirs(work, exist_ok=True)
    if a.filemap:
        os.makedirs(a.filemap, exist_ok=True)
    sets = [x for x in a.sets.split(",") if x]
    unknown = [x for x in sets if x not in dict(SETS)]
    if unknown:
        print(f"replay: unknown sets {unknown}; the sets are {[n for n, _ in SETS]}")
        return 2
    todo, missing = units(base, sets)
    results, failed = {}, []
    for tag, which in PASSES:
        tree = (base, branch)[which]
        res = {}
        with cf.ThreadPoolExecutor(max(1, a.jobs)) as ex:
            fm = a.filemap if tag == "base1" else None  # (one base pass records; it changes nothing in the run)
            futs = {ex.submit(run_one, tree, u, work, tag, a.timeout, a.dump, fm): u for u in todo}
            for fu in cf.as_completed(futs):
                r = fu.result()
                if r is None:
                    u = futs[fu]
                    failed.append(f"{tag}:{u[0]}.{u[3]}.{u[4]}")
                else:
                    res.update(r)
        results[tag] = res
        print(f"pass {tag}: {tree}: {len(res)} scenarios", flush=True)
    if a.range:
        return range_report(base, branch, a.range, results, sorted(failed), todo, sets)
    for name, _mods in SETS:
        if sets and name not in sets:
            continue
        part = [{k: v for k, v in results[t].items() if k.startswith(name + ":")} for t in ("base1", "base2", "branch")]
        p = compare(*part)
        print(f"replay set {name}: {p['scenarios']} scenarios, {p['repeatable']} repeatable ({p['messages']} messages), "
              f"identical on {p['identical']}; differs {p['differs']}", flush=True)
    if missing:
        print(f"replay: skipped, not in the base tree: {missing}", flush=True)
    s = compare(results["base1"], results["base2"], results["branch"])
    patterns = accepted_patterns(branch)
    counts = {k: (results["base1"][k][0], results["branch"].get(k, (None,))[0]) for k in s["differs"]}
    s["differs"], failed, accepted, stale = accept(s["differs"], sorted(failed), patterns, counts)
    named = {k for k in accepted if any(fnmatch.fnmatchcase(k, p) for p, _ in patterns if not whole(p))}
    failed = sorted(set(failed) | set(ended_early(results, named)))  # (on the branch: never accepted)
    for p, cause in patterns:
        print(f"replay: declared by design: {p}: {cause}", flush=True)
    print(f"replay: {s['scenarios']} scenarios, {s['repeatable']} repeatable on the base ({s['messages']} messages), "
          f"branch identical on {s['identical']}; differs {s['differs']}; not repeatable {s['not_repeatable']}; "
          f"failed passes {sorted(failed)}; accepted {accepted}; stale {stale} (stderr in {work})")
    if a.dump and s["differs"]:
        k = s["differs"][0]
        sname, label, scen = k.split(":", 2)
        f1, f2 = (os.path.join(work, "dump", t, sname, label, scen + ".jsonl") for t in ("base1", "branch"))
        x, y = (open(f).read().splitlines() if os.path.exists(f) else [] for f in (f1, f2))
        i = next((j for j, (u, v) in enumerate(zip(x, y)) if u != v), min(len(x), len(y)))
        print(f"first difference of {k}: message {i} ({f1} vs {f2})")
    return 1 if s["differs"] or failed or stale or not s["repeatable"] else 0


if __name__ == "__main__":
    sys.exit(main())
