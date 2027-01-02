<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# CBTS Layer C — Coverage Collection

CI tooling that captures per-test **function/class-level** coverage — which product functions each
test entered — across a stage's whole process tree. CI infrastructure only: nothing ships in the
product wheel, and every file here is a no-op unless `CBTS_COVERAGE_CONFIG` is set.

Capture uses `sys.monitoring` `PY_START` (Python 3.12+). Each function a test enters fires the
callback once, then that code object is disabled until the next test, so overhead scales with the
number of distinct functions entered rather than with lines executed.

`COLLECTION.md` describes the data model and its blind spots; `../selection/SELECTION.md`
covers how the consumer uses the result.

## Report output

With `--out-dir`, `pystart-report` writes only a small `cbts_report/index.html` summary by default.
The normal `cbts_pystart_report.tar.gz` still contains the SQLite DB and that summary once each.
Keep both members and their paths: the selector reads `cbts_touchmap.sqlite`; trt_jenkins reads
the index for web publication, and forest reads it for coverage history. The publisher generates
its own per-file pages from SQLite, so those pages need not be generated in L0 too.

Both trt_jenkins and forest parse these lines as plain text after stripping HTML tags:

- `N tests · M product files touched · K data files merged.` gives the test, touched-file,
  and merged data-file counts.
- `coverage rate: files A/B (P%), functions C/D (Q%)` gives the covered and total counts
  for files and functions. Keep the percentages in the line; trt_jenkins also stores them.
  The reporter emits this line when `--source-root` is set, as it is for the final Jenkins archive.

Full HTML remains available on demand:

```bash
PYTHONPATH=jenkins/scripts/cbts python3 -m cbts.command coverage collection pystart-report \
  --glob='.cbtscov.*.sqlite' --out-sqlite=cbts_touchmap.sqlite \
  --out-dir=cbts_report --source-root=. --full-html
```

The post-merge coverage stage retains its ten-minute timeout; early architecture uploads retain
their fifteen-minute timeout. AI analysis remains parallel: its HTTP request runs on the agent
through `sh`, with a 15-second connection timeout and a 540-second total request timeout inside
the existing ten-minute AI stage budget. Normal PR CI can test the reporter, but collection is
gated on a `PostMerge` job name. An end-to-end Jenkins check needs a dedicated replay/job using
the PR code and retained coverage inputs.

## Files

This package (`cbts.coverage.collection`) holds the library code; the two files Python's `site`
machinery / pytest actually load by bare name live outside the `cbts` package, in
`jenkins/scripts/cbts/cbts_injectors/`, and import this package normally.

| File | Role |
|---|---|
| `pystart.py` | The tracker: a `sys.monitoring` tool (id 4) recording, per test context, the set of product `(file, qualname)` entered, plus outcomes and taints. Writes one compact SQLite per process. |
| `../../../cbts_injectors/sitecustomize.py` | The bootstrap: starts the tracker in every Python process under `CBTS_COVERAGE_CONFIG`, reads the rcfile and the process role, subscribes product processes to the context channel, and saves periodically so coverage survives a non-clean exit. |
| `../../../cbts_injectors/cbts_plugin.py` | The pytest plugin (`-p cbts_plugin`): owns the context channel, announces each test, records outcomes, and flushes the session's record at the end. |
| `channel.py` | The context channel: an `AF_UNIX` broadcast of the current test from the pytest process to its subprocesses, plus the taint records produced when that guarantee fails. |
| `pool.py` | The `MPIPoolExecutor.__init__` patch, forwarding the channel address to spawned pool workers. Kept apart from the plugin so the bootstrap can use it without importing pytest. |
| `compact_db.py` | The compact schema, the leaf writer, and the merge-closed reducer. Strings live once in dimension tables; process identity makes hierarchical merges idempotent. |
| `hooks.py` | Explicit callback registry the bootstrap installs into when active, so peers (the pool patch, the pytest plugin) can call back without importing the guest-injected `sitecustomize` module. |
| `import_watch.py` | The generic meta-path import-completion watcher (run a callback once a named module finishes executing), used by the bootstrap to install the pool patch as `mpi4py.futures` finishes importing, and to patch `_sync_set_data` as `mpi4py.futures._lib` finishes importing. |
| `process_roles.py` | Generic launch-target detection: opts pip/cmake/ninja/Ray-infra subtrees out of instrumentation, and identifies an `mpi4py.futures` pool worker so only that process type defers activation. |
| `extract_inputs.py`, `../../command/coverage/collection/extract_inputs.py` | Post-merge archive staging helper (`cbts.command coverage collection extract-inputs`): streams `.cbtscov*.sqlite`, `.cbtsnative*.spool`, `.cbtsroster*.pending` and JUnit XML files from per-stage archives with retry deduplication and process-group `--exec-timeout` cleanup. |
| `../../command/coverage/collection/pystart_report.py` | The CLI (`cbts.command coverage collection pystart-report`): unions compact databases and emits `--out-sqlite` (the selector artifact), `--out-dir` (a summary; add `--full-html` for per-file pages) and `--out-json` (the full `test -> [file::qualname]` map). |
| `toolchain_probe.py`, `../../command/coverage/collection/toolchain_probe.py` | Dynamic toolchain ABI & repository coupling probe (`cbts.command coverage collection toolchain-probe`): compiles C++/CUDA canary translation units with the active toolchain and scans the repository to generate a versioned JSON fact profile (`cbts-toolchain-facts-v1`) decoupling clone suffixes, `.init_array`/NVCC stub conventions, external namespaces, `CUDADriverWrapper` consumer prefixes, and source-reading unit tests. |
| `native_build_graph.py`, `../../command/coverage/collection/native_build_graph.py` | Post-merge C/C++/CUDA build-graph extractor (`cbts.command coverage collection native-build-graph`): prepares the CMake `codemodel-v2` query and combines `codemodel-v2` (`backtraceGraph` and `compileGroups[].backtrace` build-script cones), `ninja -t deps`, in-process `libzstd.so.1` `.cubin.tar.zst` decompression, and parallel ELF `.o`/precompiled `.a`/`.so`/`.cubin` extraction (`STT_FUNC`/`STT_GNU_IFUNC`, sub-TU `<obj>#<sym>` + `<sym>#`/`<poly>#`/`<obj>#<shared>` hubs, dynamic `so_sym:` intersection, iterative Tarjan SCC bitmasks, `_ZTI` inheritance, non-COMDAT `STB_WEAK` hooks, and `.init_array` direct/indirect constructors) into interned `native-build-graph-v3` `.json.gz` without changing compiler flags. |
| `native_runtime.py`, `cbts_cuda_hook.c` | Four-way runtime cross-language portal and CUDA kernel probes (`torch._ops` / C++ `at::addGlobalCallback` dispatcher, PEP 489 `ExtensionFileLoader` `create_module`/`exec_module` + zero-mutation `pybind11`/`nanobind` C++ heap-type `sys.monitoring` `CALL` capture + C static/instance descriptor and pickle-state-hook wrapping, loader-mapped `ctypes.CDLL` `_CFuncPtr.__dict__` tagging, and `LD_PRELOAD=libcbts_cuda_hook.so` CUDA Runtime/Driver + `cuGetProcAddress*` + CUDA Graph capture/node/update/destroy + fork-safe pure-C++ child exit spooling + separate loss/overflow tainting), bulk-flattened into `file-v3` SQLite rows by `pystart-report --native-build-graph`. |
| `coveragerc.template`, `make_coveragerc.sh` | The runtime rcfile: `[run] source`, `include` and `data_file`, with `@...@` placeholders substituted into `$JOB_WORKSPACE/.coveragerc`. |

The default scope covers library Python from both the installed wheel and checkout, all Python
under `examples/`, `scripts/` and `tests/test_common/`, and the root and `tests/` conftest files.
The Python bootstrap resolves `%(repository_root)s` from its own location in the checkout, so K8s
and SLURM use the checkout visible to their test process. Include patterns match repository-relative
paths with `fnmatch` semantics (`*` also matches `/`). Extending collection does not extend the
coverage selector's core-Python eligibility rules.

Source roots and filenames resolve symlinks before membership checks. Installed
`site-packages/tensorrt_llm/` and `dist-packages/tensorrt_llm/` paths retain the same library
identity even when the virtual environment is inside the checkout. The report skips unrelated
top-level directories when the configured include patterns name literal top-level paths.

## When it runs

`jenkins/L0_MergeRequest.groovy` decides pipeline-level eligibility and propagates it through
`testFilter[cbts_coverage]`: `ENABLE_CBTS_COVERAGE` and the official post-merge pipeline gate.

`isCbtsStage()` in `jenkins/L0_Test.groovy` gates each stage on that flag plus:

- not a perf stage, a Ray stage (`-Ray-` in the name), or a TensorRT / CPP stage
- single-GPU and single-node multi-GPU stages, including pre-merge-labeled stages run there
- functional multi-node stages collect through shared-workspace rank synchronization using
  the topology already exported by Slurm or the EFA launcher
- not listed in `CBTS_EXCLUDE_STAGES`

Non-CBTS stages get an empty `.coveragerc` and run uninstrumented.

## Process roles

Every instrumented process is told what it is through `CBTS_PROCESS_ROLE`:

| Value | Set by | Effect |
|---|---|---|
| `outer_pytest` | `jenkins/L0_Test.groovy`, beside the other `CBTS_*` vars | tracker starts at once; the plugin owns context announcements and installs the pool patch |
| `inner_pytest` | `tests/integration/defs/test_unittests.py` | tracker starts at once; holds the inherited `CBTS_TEST_ID` for the whole batch and installs the pool patch itself |
| *(unset)* | — | product process: pool workers, `trtllm-serve`, helper subprocesses |

`sitecustomize.py` **pops** the variable, so a role describes exactly one process — the workers and
servers an outer pytest spawns come up unlabelled, which is what they are. `CBTS_STAGE`, set
alongside it, names the stage the coverage is attributed to.

Build tooling (`pip`, `setup.py`, `cmake`, `ninja`) and Ray infrastructure (`default_worker.py` and
friends) opt themselves and their spawned subtree out. pip and raylet launch these, so there is
nobody to hand them a role; they are recognised from their launch target — the `-m` module or the
script name, parsed out of the interpreter's own options.

A product process subscribes to the context channel, then enables `PY_START` — immediately, for
every process except one: an `mpi4py.futures` pool worker (`MPIPoolExecutor`'s dynamic
`MPI_Comm_spawn`, detected by `process_roles.is_mpi_pool_worker()`). See the next section for why
that one process type defers both steps.

## The context channel

The pytest process owns the current test and broadcasts it to its subprocesses over an `AF_UNIX`
socket. Frames are newline-terminated: `C <seq> <nodeid>` announces a context, `X <seq>` ends the
session, `A <seq>` acknowledges, and `I <process_uid>` identifies a subscriber as it joins.

Registering a subscriber and sending it the current context happen under one lock, so a process
joining while an announcement is in flight sees the old context or the new one, never neither. It is
on the right context before `subscribe()` returns, because the first frame is read there rather than
on the reader thread.

Subscribers acknowledge each announcement, and `announce()` waits for those acknowledgements before
the test body runs. That is what keeps a reused pool worker from spending the start of a test
answering to the one before it.

At session end the producer announces `X`, then waits for every subscriber to take its final save
and disconnect; once they have, the stage's output directory is quiet and the results tar can read
it. A subscriber that misses a deadline has its socket closed, which prompts that final save — a
signal would prevent it.

The channel's address is announced via the `CBTS_CONTEXT_SOCKET` environment variable. Everything
that gets it through ordinary process launch — a fork+exec'd child, or an `mpirun`-launched
`MPICommExecutor` sibling (`mpirun` is itself invoked as a subprocess of the already-running,
already-`pytest_configure`'d outer pytest, e.g. `tests/integration/defs/common.py`'s
`venv_mpi_check_call`, so it inherits the live environment, address included, same as any child) —
subscribes immediately at interpreter startup.

An `MPIPoolExecutor` worker is the one exception: it is spawned via `MPI_Comm_spawn`, which does not
inherit a live environment the way fork+exec does — mpi4py captures an environment snapshot once, at
`MPI_Init` time, likely before `pytest_configure` ever bound the channel. So a worker's own address
instead arrives later, forwarded by mpi4py itself: the coordinator's patched `MPIPoolExecutor.__init__`
(`install_pool_env_patch`) merges it into the `env` kwarg of every pool it builds, and mpi4py carries
that `env` dict inside the `options` payload applied by `_lib._sync_set_data`
(`os.environ.update(data.pop('env'))`) during the worker's MPI sync handshake — which always runs
before `server_exec` (the task loop, the only place product code runs).

Rather than attempt (and always fail) an immediate subscribe for this one process type, the bootstrap
defers its whole activation — subscribe and `PY_START` together — to that handshake: `sitecustomize.py`
wraps `_sync_set_data` itself (`_install_worker_sync_hook`), so it fires right as the address lands and
before any product code has run. Nothing is lost by waiting that long, since nothing would have run
yet anyway.

## Granularity

- **Integration tests**: the outer pytest carries `-p cbts_plugin`, so each test-db entry — one
  pytest item — is its own context.
- **Unit tests** (`test_unittests_v2[entry]`): the inner pytest carries no plugin, so the whole batch
  runs under the one inherited `CBTS_TEST_ID`, which equals the test-db entry. This matches CBTS's
  selection granularity.
- `co_qualname` gives `Class.method`, so results roll up function → class → file. A named closure
  (a decorator's `wrapper`, a registered callback) keeps its full nested qualname and rolls up the
  same way; only a generator expression or lambda frame is skipped, since neither has a positional
  identity to record one by. See `COLLECTION.md` §5.1.

## Taint

A touch row claims a test entered a symbol. That holds only if the recording process was on the
right context at the time, which is what the channel guarantees. Where it cannot, the affected rows
are **tainted**: kept, and marked as not to be trusted. Taint describes the map's fidelity, not
whether a test passed — `outcome` covers that.

Taint and `outcome` are recorded through different mechanisms because they come from different
subsystems: taint is the channel/subscriber system self-reporting an anomaly it detected, while
`outcome` is pytest's own result for the test, recorded directly by the plugin. They are not,
however, independent inputs to the consumer: a test that failed outright is not safe to skip
regardless of how trustworthy its coverage is, exactly like a tainted one, so
`TouchDB.incomplete_capture_tests()` combines both (plus an unsaved-process check) into the one "not
safe to skip" query rather than gating on taint alone.

### Two kinds

| `kind` | Claim | You cannot trust |
|---|---|---|
| `attribution` | The rows recorded under this test may belong to a different one. | what is **there** |
| `incomplete` | The rows recorded under this test are correctly attributed, but some are missing. | what is **absent** |

These are two halves of one event rather than alternatives. When a subscriber stops keeping up while
test A is current and test B starts, B's work keeps landing on A: A is `attribution`-tainted, and B —
with every test after it — is `incomplete`. One failure therefore writes rows of both kinds against
different tests.

Both force a re-run, so the selector treats them alike. The distinction is for whoever reads the
map: an `attribution` row says the coverage recorded here is suspect, an `incomplete` row says it is
sound but partial.

### Who records what

Two recorders, because they see different failures and neither sees the other's.

The **producer** sees subscribers that misbehave — one that stops acknowledging, or never leaves at
session end. It knows which announcement each failure belongs to, so it names individual tests.

A **subscriber** records the one failure the producer structurally cannot see: its own failure to
join. A process that never connected has no socket, no identity and no entry in any table. If it
does not flag itself, nothing does.

### Scope

A taint names `(process_uid, test, kind, reason)`, and the `test` carries the scope. A real nodeid
taints that test alone; the **empty context** taints every test in the stage, for a recorder that
cannot say which tests it covers.

Losing a subscriber spoils both halves at once: the context it was still recording under collects
the replacing test's work, and every test announced from the loss onward never receives its coverage,
since ejecting a subscriber closes its socket and makes it save and stop. The producer names both,
because it announces every test itself — it remembers which subscribers it lost and at which
announcement, then expands that into one row per affected test when the taints are read at session
end. Tests announced before the loss are untouched.

That fan-out is a default, not a certainty: an EOF the producer can trace to a confirmed-dead process
(a ticket file the subscriber held for its lifetime, checked as described in
`ContextServer._confirmed_dead`) narrows to the one test it was on, since a dead process cannot
record anything else, named or not. An EOF that is not confirmed dead falls back to the fan-out — the
subscriber may still be running, wedged on a stale context.

A process that fails to join cannot be that precise. Everything it records lands on the context it
was spawned with, so that context earns an `attribution` row; never having heard an announcement, it
cannot name the tests missing its coverage, so that half is stage-scoped. Where such a process really
did serve exactly one test the stage scope over-reports, forcing re-runs that were not needed — the
cheap error, chosen over the silent one.

`ContextSubscriber.subscribe()` takes an optional `diagnostics` mapping — arbitrary `{key: value}`
facts a subscriber wants remembered about itself, kept if it is later dropped for a reason worth
knowing more about it for (a confirmed death, or an ordinary voluntary leave — see
`ContextServer._promote_diag_locked`), since nothing can be read from it anymore once it has
exited. `sitecustomize.py` currently sends its own command line and, if it was forked from inside a
real pytest's test body (e.g. an inner-pytest batch's own worker), the `PYTEST_CURRENT_TEST` it
inherited — but the mechanism itself carries whatever is sent, with no fixed fact set. These reach
the merged `cbts_touchmap.sqlite` as `process_diagnostic`, queryable through
`process_diagnostic_rows` joined on `taint_rows.process` — see `COLLECTION.md`. Diagnostic only:
the taint's `reason` stays the stable `subscriber_confirmed_dead`
enum value regardless of what, if anything, is known about the process.

### Reasons

| Reason | Kind | Recorded by | Scope |
|---|---|---|---|
| `context_not_acknowledged` | `attribution` | producer | the **superseded** test — a subscriber that misses an announcement keeps recording under the context it still believes current, so that is where the next test's work lands |
| `subscriber_confirmed_dead` | `incomplete` | producer | the **one test it was on** — an EOF traced to a confirmed-dead process (its ticket is unheld); it cannot possibly have recorded anything past that |
| `did_not_finish_before_deadline` | `incomplete` | producer | the **last** test — a subscriber still connected when the drain deadline expired, so its final save may not have happened |
| `unreachable_on_subscribe` | `incomplete` | producer | the **current** test directly — a connection was accepted but the current context could not be delivered to it; the subscriber is also dropped, which taints every later test too, via `subscriber_stopped_recording` |
| `subscriber_stopped_recording` | `incomplete` | producer | **every test from the loss onward** — a subscriber ejected for missing an ACK, dropped for never receiving a context, or lost to an EOF that is *not* confirmed dead (it may still be running, wedged on a stale context) |
| `context_channel_unreachable` | both | the subscriber | `attribution` on its spawn context, `incomplete` stage-scoped |
| `no_context_channel` | both | producer | stage-scoped — `pytest_configure` could not bind, so every process spent the session on its spawn context |
| `py_start_unavailable` | `incomplete` | the process | stage-scoped — `sys.monitoring`'s `PY_START` tool failed to register, so this process records zero touches for its whole life |
| `pool_env_unavailable` | both | the coordinator | stage-scoped — forwarding the channel address into a spawned pool worker's env failed, so that worker has no later retry to find it either |
| `context_switch_failed` | both | the producer | `attribution` on the current test, `incomplete` stage-scoped — the producer's own per-test context switch or announcement to subscribers failed |
| `session_teardown_failed` | both | the producer | stage-scoped — something in session teardown failed outside the narrower paths that already self-taint |

### Storage

Taints live in the leaf database of whichever process recorded them, so they need no separate
artifact and no separate collection path: the ordinary `.cbtscov.*.sqlite` glob picks them up and the
ordinary reducer unions them.

A taint names the process whose rows are in doubt, which is not always the process that wrote the
file — the producer records taints about its subscribers, which is why subscribers send
`I <process_uid>` on connect, the same uid their own leaf database carries. Those uids are inserted
into `process` without implying the process ever ran a test to completion.

## Output

Every instrumented process checks every `CBTS_PERIODIC_SAVE_SECONDS` (default 5s) and rewrites its
leaf only when its record changed since the last save (or after a fork), and the pytest process
flushes the session's whole record — touches, outcomes and taints — at `pytest_sessionfinish`.

Per-process `.cbtscov.<stage>.<host>.X<rand>.pid<N>.sqlite` files ride back inside the standard
`results-<stage>.tar.gz` under `cbts/`. Travelling inside a compressed tarball keeps their plaintext
product paths away from the publish-artifacts guardword scanner, which byte-matches raw files and
does not recurse into archives.

On post-merge runs, `L0_MergeRequest.groovy` uploads SQLite-only x86 and SBSA checkpoints once their
single-GPU stages finish. The selector reads the final combined artifact rather than those early
checkpoints. The later Test Coverage stage merges all collected single-GPU and multi-GPU files
through `pystart_report.py` and uploads
`cbts_pystart_report.tar.gz`, holding `cbts_touchmap.sqlite` (the indexed selector artifact, with a
`meta` table carrying the coverage rate) and `cbts_report/index.html` (the summary). Add
`--full-html` to also generate the split HTML report.

For a coverage-rate report, pass the checkout as `--source-root`. The report reads include patterns
from the same template as the collector, so its denominator covers the same library, examples,
scripts, test_common and conftest scope.

Every database uses schema version 5. `case_stage` stores a bare test ID beside its stage ID, and
logical views reconstruct the selector's `<stage>/<test>` key. Integer IDs are local to a database,
so the reducer resolves stage names, test IDs, file paths, qualnames and process UIDs when merging.
`touch_rows`, `taint_rows` and `test_case_meta` expose the reconstructed logical rows.

## Query the touch DB

Which tests to run for a change, from `cbts_touchmap.sqlite`:

```python
import sqlite3
c = sqlite3.connect("cbts_touchmap.sqlite")
# file-level (phase 1): any test that entered a function in the changed file
c.execute("SELECT DISTINCT test FROM touch_rows WHERE file = ?",
          ("tensorrt_llm/_torch/pyexecutor/py_executor.py",)).fetchall()
# function-level (phase 2): tests that entered a specific function/method
c.execute("SELECT DISTINCT test FROM touch_rows WHERE file = ? AND qualname = ?",
          ("tensorrt_llm/_torch/pyexecutor/py_executor.py", "PyExecutor.forward")).fetchall()
# per-stage: coverage is attributed to the stage it came from
c.execute("SELECT DISTINCT test FROM touch_rows WHERE file = ? AND stage = ?",
          ("tensorrt_llm/_torch/pyexecutor/py_executor.py", "RTXPro6000D-PyTorch-1")).fetchall()
# native C/C++/CUDA file-level (`file-v3`): stored in `native_touch` (`touch_rows` is Python-only)
c.execute("SELECT DISTINCT s.name, cs.test FROM native_touch nt "
          "JOIN case_stage cs ON cs.id = nt.case_stage_id "
          "JOIN stage s ON s.id = cs.stage_id "
          "WHERE nt.kind = 'file' AND nt.target = ? AND cs.test != ''",
          ("cpp/tensorrt_llm/kernels/kdaDecode/kdaDecodeLegacy.cu",)).fetchall()
# coverage rate + schema version
dict(c.execute("SELECT key, value FROM meta"))
```

A `(test, stage)` is safe to skip only when its coverage is complete: the test passed, and the
channel vouched for it. Force-run anything else:

```python
# rows NOT safe to skip
c.execute("SELECT test, stage FROM test_case_meta WHERE test != '' AND "
          "(outcome IS NULL OR outcome != 'passed' OR tainted != 0)").fetchall()
# every test whose coverage is in doubt, which half is in doubt, and why
c.execute("SELECT process, test, stage, kind, reason FROM taint_rows").fetchall()
```

## Smoke test

```bash
CBTS_DIR="$(pwd)/jenkins/scripts/cbts"
COV_DIR="${CBTS_DIR}/cbts/coverage/collection"
export TRTLLM_WHEEL_PATH=/usr/local/lib/python3.12/dist-packages
export JOB_WORKSPACE=/tmp/cbts_smoke STAGE_NAME=smoke-x86_64-1
"${COV_DIR}/make_coveragerc.sh"
export PYTHONPATH="${CBTS_DIR}/cbts_injectors:${CBTS_DIR}:${PYTHONPATH:-}"
export CBTS_COVERAGE_CONFIG="${JOB_WORKSPACE}/.coveragerc"
export CBTS_STAGE="${STAGE_NAME}" CBTS_PROCESS_ROLE=outer_pytest
while IFS= read -r entry; do
    case "${entry}" in
        LD_PRELOAD=*) if [ -n "${entry#LD_PRELOAD=}" ]; then export "${entry}"; else unset LD_PRELOAD; fi ;;
        CBTS_TORCH_DISPATCH_SO=*) export "${entry}" ;;
    esac
done < <(PYTHONPATH="${CBTS_DIR}" python3 -m cbts.coverage.collection.native_runtime "$(pwd)")
cd tests/integration/defs
pytest -p cbts_plugin -vs "accuracy/test_llm_api_pytorch.py::TestQwen3_6_35B_A3B::test_nvfp4_w4a16"
cd "${JOB_WORKSPACE}" && PYTHONPATH="${CBTS_DIR}" python3 -m cbts.command coverage collection pystart-report --glob '.cbtscov.*.sqlite' --native-build-graph /path/to/cbts_native_build_graph_x86_64.json.gz --out-sqlite cbts_touchmap.sqlite
```


## Functional multi-node collection

`GB200-8_GPUs-2_Nodes-PyTorch-{1,2}` and
`GB200-8_GPUs-2_Nodes-PyTorch-Post-Merge-{1,2,3}` use `multi_node.py` to synchronize
persistent MGMN ranks over the shared Slurm workspace. The official-post-merge
collection gate and existing single-node context channel are unchanged. The
coverage selector continues to preserve multi-node stages/cases at baseline;
this is collection support only.

Each test waits for all configured service ranks to switch context before setup, then
requests an atomic SQLite snapshot from every rank after teardown. Final flush
proofs travel inside the existing `process_diagnostic` records, so hierarchical
merges preserve them without a schema change. The final HTML report links
`multi_node_ranks.json`, which checks the configured ranks and hosts, matching flush tokens,
coordinator evidence and existing outcome/taint metadata. Old periodic snapshots
cannot stand in for a missing final flush. Missing acknowledgments taint coverage
without changing pytest's result. See `COLLECTION.md` for CI acceptance checks.

The twelve measured stages include five GB200 shards (17 configured cases), three
GB300 2-node/8-GPU shards (17), three GB300 4-node/16-GPU shards (10), and
`DGX_B300-2_GPUs-2_Nodes-PyTorch-Disagg-PerfSanity-FUNCTIONAL-ONLY-1` (1).
The EFA shard is functional despite its name; actual performance stages remain
excluded. MGMN rank 0 on CTX_0 and GEN_0 maps to global coverage ranks 0 and 1.
Each EFA pytest coordinator uses its own role-scoped marker and flush request;
completeness requires CTX_0, GEN_0, DISAGG_SERVER and BENCHMARK, both GPU ranks,
and two distinct worker hosts. Role-scoped requests must not overwrite each other.

Coverage transfers use three explicit attempts with backoff, discard partial
archives and validate gzip/tar integrity before publishing locally. A nonzero
SCP status is retryable even when the execution helper returns rather than raises.
The merged report accepts `--expected-junit '*/results*.xml'` to include executed
cases whose entire coverage archive is absent. An observed 13/13 cannot conceal
four executed cases missing from the inputs. The `complete` flag also requires a
passed, untainted outcome. Reconcile incomplete rows with JUnit: waived tests did
not execute, and a functional failure can still have every rank's final snapshot.
Check raw flush proofs separately; neither is a passing coverage sample. This
report does not change CBTS selection.

Validate every executed case and raw rank snapshot before measuring overhead.
For A/B, keep the source revision, selected stages, GPU topology, image and test
configuration identical; force fresh execution without reusing test results.
Report pytest session duration and collector synchronization/flush time separately
from queueing, container preparation, transfer and final report generation.
Rank synchronization logs include phase, role scope and elapsed seconds.

EFA `trtllm-serve` children also save before default SIGTERM termination, including
Uvicorn's signal replay after graceful shutdown. The process still exits with
its original signal status. A failed final save closes without LEAVE; EFA's
strict context channels preserve that incomplete status even if EOF races with
STOP. Other stages retain their existing channel and signal behavior.
