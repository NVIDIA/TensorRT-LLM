<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# LLVM BOLT in TensorRT-LLM

[LLVM BOLT](https://github.com/llvm/llvm-project/tree/main/bolt) reorders the machine
code of an already-linked ELF using a profile of a real run, so that hot basic blocks and
hot functions end up adjacent and cold ones are split away. It recovers instruction-cache
and iTLB locality that the compiler cannot see from a single translation unit. It does not
recompile anything: input is a linked `.so`, output is a different linked `.so`.

The integration has two halves that are useful to keep apart:

- **The build side** makes TensorRT-LLM's native libraries *rewritable* by BOLT
  (`ENABLE_BOLT_COMPATIBLE=ON`, in [`cpp/CMakeLists.txt`](../../cpp/CMakeLists.txt)). This is a property of the
  artifact, not an optimization — a BOLT-compatible build is a normal build that happens
  to carry relocations and symbols.
- **This toolkit** records a profile from a serving workload, merges it into a *profile
  bundle*, and applies that bundle to a BOLT-compatible artifact. A bundle is portable
  across nearby commits, so the slow part (profiling on GPUs) runs post-merge and the
  cheap part (apply) runs wherever an optimized artifact is wanted.

## What is turned on today

| | State |
| --- | --- |
| Architecture | `aarch64-linux-gnu` only. x86_64 builds are BOLT-*compatible* but no profile bundle is produced or promoted for them. |
| Libraries optimized | `libtensorrt_llm.so`, `libnvinfer_plugin_tensorrt_llm.so`, `libth_common.so` (see [Scope](#scope-which-elfs-get-bolted)) |
| Profile producer | Post-merge [`BoltProfileGen.groovy`](../../jenkins/BoltProfileGen.groovy), driving perf-sanity workloads on a Slurm cluster |
| Consumers | Pre-merge build tarball, post-merge `bolted-` tarball variant, released SBSA wheel, SBSA release image's installed wheel |
| Pinned `llvm-bolt` | [`internal/llvm_bolt_version.sh`](internal/llvm_bolt_version.sh) (currently 21.1.5) |

## File map

| Path | Role |
| --- | --- |
| [`bolt_lib.sh`](bolt_lib.sh) | The engine. Library discovery and the instrument / merge / optimize / install stages. Self-contained: needs only `llvm-bolt` and an installed TensorRT-LLM. |
| [`run_local.sh`](run_local.sh) | Developer entry point. Drives `bolt_lib.sh` stages as `preflight` / `instrument` / `profile` / `merge` / `optimize` / `all` / `reset`. |
| [`apply_bolt.py`](apply_bolt.py) | Apply a bundle to a packed artifact — a release tarball or a standalone `.whl` — without a recompile. Repacks and fixes the wheel `RECORD`. |
| [`manifest.py`](manifest.py) | Build and verify `manifest.json`, which pins a bundle to the exact ELFs, toolchain, and workloads it came from. |
| [`setup_env.sh`](setup_env.sh) | Overlay a BOLT-compatible wheel into a runtime-capable container without destroying its `tensorrt` install. |
| [`internal/check_a53_veneers.py`](internal/check_a53_veneers.py) | Refuse to BOLT an AArch64 binary carrying erratum-843419 veneers (silent miscompile otherwise). |
| [`internal/llvm_bolt_version.sh`](internal/llvm_bolt_version.sh) | The single `llvm-bolt` version pin, sourced by every step. |
| [`internal/stage_llvm_bolt.sh`](internal/stage_llvm_bolt.sh) | Put the pinned `llvm-bolt` on `PATH`, downloading the LLVM release if it is missing. |
| [`internal/perf_instrument_hook.sh`](internal/perf_instrument_hook.sh) | `POST_INSTALL_HOOK` for the perf-sanity harness: instruments the installed libs on each node before any rank loads them. |
| [`internal/slurm_merge.sh`](internal/slurm_merge.sh) | Cluster-side fan-in: gather every workload's `.fdata`, merge, build the manifest, package the bundle, optionally apply. |
| [`internal/artifactory.sh`](internal/artifactory.sh) | NVIDIA-internal glue: `package`, `promote`, `pull-latest`, `resolve-latest` against the branch-keyed profile store. |
| [`internal/apply_latest.sh`](internal/apply_latest.sh) | The CI "consume" step: pull a branch's promoted bundle, stage `llvm-bolt`, apply it. Fatal on every failure. |

Outside this directory:
[`bolt_profiling.py`](../../tensorrt_llm/_torch/bolt_profiling.py) (runtime counter reset),
[`Dockerfile.bolt`](../../docker/Dockerfile.bolt) (bundle overlay layer),
[`BoltProfileGen.groovy`](../../jenkins/BoltProfileGen.groovy) (producer), and the BOLT
branches in [`Build.groovy`](../../jenkins/Build.groovy),
[`L0_Test.groovy`](../../jenkins/L0_Test.groovy),
[`BuildDockerImage.groovy`](../../jenkins/BuildDockerImage.groovy),
[`L0_MergeRequest.groovy`](../../jenkins/L0_MergeRequest.groovy), and
[`get_wheel_from_package.py`](../get_wheel_from_package.py).

## The build side: `ENABLE_BOLT_COMPATIBLE`

`cmake -DENABLE_BOLT_COMPATIBLE=ON` (CI passes it through
`build_wheel.py --extra-cmake-vars ENABLE_BOLT_COMPATIBLE=ON`) changes five things:

- `-Wl,--emit-relocs` on every link, which is what produces the `.rela.text` section BOLT
  needs to know where control flow actually goes.
- `-fno-reorder-blocks-and-partition` (GCC only) and `-fno-plt`.
- `-mno-fix-cortex-a53-843419` on AArch64 GCC links. Ubuntu's aarch64 GCC enables the
  erratum workaround by default; the veneers it emits make BOLT plant an `x16` trampoline
  mid-function and destroy a live register. See `internal/check_a53_veneers.py` for the
  full mechanism — the failure mode is a `SIGSEGV` at runtime with no diagnostic from any
  build stage, which is why both the apply path and the optimize stage scan for veneers
  before running `llvm-bolt`.
- `CMAKE_STRIP` is forced empty, and nanobind modules are built with `NOSTRIP`. A stripped
  binary is not BOLT-able.
- [`build_wheel.py`](../build_wheel.py) forces `NVRTC_DYNAMIC_LINKING=ON`, because the static NVIDIA libraries
  have no relocations to emit.

C++ test binaries in the CI bundle deliberately drop `-Wl,--emit-relocs`
([`cpp/tests/CMakeLists.txt`](../../cpp/tests/CMakeLists.txt)): BOLT only ever consumes the wheel's libraries, and the extra
relocation records are pure size on the tests.

The two checks that enforce this later are `is_bolt_applicable` in both `bolt_lib.sh` and
`apply_bolt.py`. They look for `.rela.text`; an ELF that has a matching profile but no
relocations aborts the apply rather than being optimized on guesswork, because
`llvm-bolt` would happily rewrite it and exit 0.

## Scope: which ELFs get BOLTed

`find_tensorrt_llm_libs` in `bolt_lib.sh` resolves the installed `tensorrt_llm` package
directory (via `importlib.util.find_spec`, without importing it) and emits exactly three
libraries:

```text
<pkg>/libs/libtensorrt_llm.so*
<pkg>/libs/libnvinfer_plugin_tensorrt_llm.so*
<pkg>/libs/libth_common.so*
```

The glob is deliberately narrow. `libs/*.so*` would also match the KV-transfer wrappers
(`libtensorrt_llm_{nixl,ucx,mooncake}_wrapper.so`), and instrumenting those has been
observed to stall disaggregated generation-worker bring-up — the gen server never reaches
ready and the router waits forever.

The Python bindings, `libtriton_tensorrtllm.so`, and `trtllmExecutorWorker` were in the
original scope but are **currently disabled** (commented out in `bolt_lib.sh`). The
bindings' BOLT static initializer runs in the orchestrator and in every spawned IPC
worker, and is the prime suspect for an intermittent disaggregated worker-init hang. If
you re-enable them, re-enable the matching entries in `_TARGET_LIB_SUBSTRINGS` in
[`bolt_profiling.py`](../../tensorrt_llm/_torch/bolt_profiling.py) in the same change — a library listed there but
not instrumented will fail clear-symbol resolution and, under
`TLLM_BOLT_CLEAR_STRICT=1`, fail the profiling run.

`BOLT_EXTRA_LIBS` (newline- or space-separated absolute paths) appends targets without
editing the script.

## Profile bundles

A bundle is a `.tar.gz` of per-library profiles plus a manifest:

```text
libtensorrt_llm.yaml                 # or .fdata
libnvinfer_plugin_tensorrt_llm.yaml
libth_common.yaml
manifest.json
```

Profile file names are the ELF basename with **one** trailing `.so` removed, which is why
multi-dot names such as `bindings.cpython-312-aarch64-linux-gnu.so` map to
`bindings.cpython-312-aarch64-linux-gnu.yaml`. A library is in scope for an apply if and
only if a matching profile exists; `.yaml` wins over `.fdata`.

YAML is the preferred form: it is function-name-keyed, so it survives small code changes
and, with `-infer-stale-profile`, remains applicable across nearby commits. That property
is what lets CI apply a post-merge bundle to a later pre-merge build.

`manifest.json` (built by `manifest.py`) records the architecture triple, glibc,
`llvm-bolt` version, source ref, the workloads actually profiled, SHA-256 of every
*original* (pre-BOLT) ELF, and SHA-256 of every profile. `apply_bolt.py` picks up a
`manifest.json` sitting next to the profiles automatically and reports drift; pass
`--strict` to make drift fatal instead of a warning.

## Applying a bundle

Recording a profile is documented separately; this section covers only applying a bundle
that already exists. It needs the pinned `llvm-bolt` on `PATH` — source
[`internal/stage_llvm_bolt.sh`](internal/stage_llvm_bolt.sh), which is a no-op if the
toolchain is already there — and no NVIDIA network access.

The input to an apply is always an **un-BOLTed** build: one compiled with
`ENABLE_BOLT_COMPATIBLE=ON`, so it carries the relocations BOLT needs, but not yet
optimized. BOLT is not designed to be run on its own output, and nothing in this toolkit
detects that it has been — the `.rela.text` and veneer checks answer "was this built for
BOLT?", not "has this already been BOLTed?". If you are unsure of a binary's history,
start from a fresh un-BOLTed build rather than optimizing what you have.

That distinction matters for published container images, which can carry both:

- The **profile bundle** at `$TRTLLM_BOLT_PROFILES` (`/opt/tensorrt_llm/bolt/profiles`),
  added as a thin overlay layer by `docker/Dockerfile.bolt`. It exists so you can
  reproduce an optimized build from your own un-BOLTed source build, offline. The commit
  it was generated from is on the image as the label
  `com.nvidia.trtllm.bolt-profiles-ref`; it is the latest *promoted* bundle, so it may
  come from a slightly different commit than the image.
- The **installed wheel**, which on SBSA release images is already BOLT-optimized at image
  build time. Do not point an apply at that install.

To optimize an un-BOLTed install in place:

```bash
scripts/bolt/run_local.sh optimize --profiles "$TRTLLM_BOLT_PROFILES"
```

`optimize` backs up the in-scope ELFs to `$BOLT_WORK_DIR/original` if that has not happened
yet, runs `llvm-bolt`, and installs the results over the originals. The backup is what
makes the step recoverable: the originals stay on disk, so a bad apply can be undone by
copying them back.

To optimize a packed artifact rather than an install, use `apply_bolt.py` directly. It
substitutes bolted ELFs into both the wheel and the surrounding release layout and
regenerates the wheel `RECORD` so `pip install` stays consistent:

```bash
python3 scripts/bolt/apply_bolt.py \
    --tarball TensorRT-LLM-GH200.tar.gz \
    --profiles "$TRTLLM_BOLT_PROFILES" \
    --output bolt-TensorRT-LLM-GH200.tar.gz

# Standalone wheel (the released SBSA manylinux wheel is not packed in a tarball):
python3 scripts/bolt/apply_bolt.py --wheel tensorrt_llm-<ver>-...-aarch64.whl \
    --profiles "$TRTLLM_BOLT_PROFILES" --output bolted.whl
```

`--dry-run` lists what would be optimized without running `llvm-bolt`. The input is never
modified, and a partial apply deletes its own output rather than leaving something that
looks finished.

## How CI uses it

### Producing a bundle

[`BoltProfileGen.groovy`](../../jenkins/BoltProfileGen.groovy) is launched from the post-merge pipeline's SBSA branch, and
can also be run on demand with explicit parameters. It:

1. Downloads the pipeline's BOLT-compatible tarball to a Slurm cluster and stages the
   pinned `llvm-bolt`.
2. Fans out one perf-sanity run per workload in `BOLT_WORKLOADS`. Each run goes through
   the normal perf harness ([`run_disagg.sh`](../../jenkins/scripts/perf/local/run_disagg.sh)), with
   `POST_INSTALL_HOOK=internal/perf_instrument_hook.sh` swapping in instrumented libraries
   once per node, inside the install lock, before any rank loads them. The harness itself
   stays BOLT-agnostic; all BOLT specifics live in the hook. The run is told to zero the
   instrumentation counters at the end of warmup (`TLLM_BOLT_CLEAR_COUNTERS=1`, handled by
   [`bolt_profiling.py`](../../tensorrt_llm/_torch/bolt_profiling.py)) so that weight load,
   JIT and graph capture do not dominate a profile that is meant to describe steady-state
   serving.
3. Runs `internal/slurm_merge.sh` once: it reconstructs the pre-instrument originals from
   the wheel, gathers every workload's per-host `.fdata` (tagging the PID field with
   `<workload>-<host>` so nothing collides), merges per library, converts to YAML, builds
   the manifest, and packages the bundle. With `BOLT_APPLY=1` it also re-BOLTs the input
   tarball in the same job.
4. With `promote=true`, uploads the bundle to the branch-keyed profile store, as both an
   immutable `bolt-profile-<ref>-<triple>.tar.gz` and a mutable `latest.tar.gz` labelled
   with a `bolt.ref` property.

The profiled set is whatever `BOLT_WORKLOADS` in the job lists, and it is expected to
change; read the job rather than this page for the current entries. Each entry is an
existing perf-sanity test id, so adding or removing coverage is a list edit, not new
harness code. Disaggregated entries are currently commented out: gen-worker bring-up under
instrumentation is still flaky, and the fan-in is all-or-nothing, so one hang throws away
every other workload's GPU hours. `BOLT_ITER_MULT` (default 64) multiplies each workload's
client iteration count to lengthen the measured window without editing the shared
perf-sanity configs.

### Store layout and pinning

```text
sw-tensorrt-llm-generic-local/llm-artifacts/bolt-profiles/<branch>/<triple>/
    bolt-profile-<ref>-<triple>.tar.gz    # immutable
    latest.tar.gz                         # mutable, labelled bolt.ref=<ref>
```

A pipeline resolves `latest` **once** (`resolveBoltProfileRef` in [`L0_MergeRequest.groovy`](../../jenkins/L0_MergeRequest.groovy))
and passes the ref down, so every consumer applies the same bundle. Without that, a
post-merge promote landing mid-pipeline would leave some stages optimized with one bundle
and some with another — each green, and the disagreement invisible. Set `BOLT_PROFILE_REF`
to pin a pull to one immutable bundle.

All reads go through [`fetch_build_artifact.sh`](../../jenkins/scripts/fetch_build_artifact.sh); writes from CI use `curl`
cluster-side, while `artifactory.sh promote` (the `jf` CLI path) is for developers.
`apply_latest.sh` deliberately drops the Artifactory credential after the pull and before
anything else runs, so neither the LLVM download nor the apply can read it.

### Consuming a bundle

| Consumer | Toggle | What it produces |
| --- | --- | --- |
| Pre-merge build ([`Build.groovy`](../../jenkins/Build.groovy)) | `boltConsume`, gated by `ENABLE_BOLT_PREMERGE_CONSUME` and `resolveBoltConsume` (main only, not release pipelines) | BOLTed tarball **replaces** canonical; original kept as `unbolted-<tarName>` |
| Post-merge build (`Build.groovy`) | `boltPublishVariant`, gated by `ENABLE_BOLT_POSTMERGE_VARIANT` | `bolted-<tarName>` published **beside** an untouched canonical, carrying a `bolt.ref` property |
| Post-merge tests ([`L0_Test.groovy`](../../jenkins/L0_Test.groovy)) | same switch, via `boltedTarArtifactPath` | aarch64 stages fetch `bolted-<tarName>` and assert its `bolt.ref` matches the pin |
| Released SBSA wheel (`L0_Test.groovy`) | `applyLatestBoltToWheel` | the published `.whl`, optimized in place |
| SBSA release image's installed wheel ([`BuildDockerImage.groovy`](../../jenkins/BuildDockerImage.groovy)) | `boltOptimizeWheel`, via [`get_wheel_from_package.py`](../get_wheel_from_package.py) | the wheel the image installs, optimized as it is unpacked |
| Profile-bundle overlay on every image (`BuildDockerImage.groovy`) | `boltOverlayEnabled`, via [`Dockerfile.bolt`](../../docker/Dockerfile.bolt) | a thin layer at `$TRTLLM_BOLT_PROFILES`; does **not** optimize the image's binaries |

Post-merge cannot use the pre-merge shape. The canonical tarball is `BoltProfileGen`'s
input, so replacing it with the optimized build would generate the next bundle from
already-optimized binaries.

`apply_latest.sh` has a deliberate exit-code contract that callers branch on:

| Code | Meaning |
| --- | --- |
| 0 | Applied |
| 1 | Usage, or the input artifact is missing |
| 2 | Apply failed (bundle present but did not apply cleanly), or `llvm-bolt` could not be staged |
| 3 | No promoted bundle for this branch and triple |
| 4 | The profile store could not be read |

Unpinned, a 3 is a legitimate skip (x86_64 has no producer). Pinned, it is fatal: the
pipeline read that exact ref minutes earlier, so a bundle that is now absent means
something is wrong, and skipping would leave downstream stages fetching an artifact that
was never published.

## Environment variables

| Variable | Used by | Meaning |
| --- | --- | --- |
| `BOLT_WORK_DIR` | `bolt_lib.sh`, `run_local.sh` | Work tree holding `original/`, `instrumented/`, `fdata/`, `bolted/` and stage markers. Default `/opt/trtllm_bolt`. |
| `FDATA_OUTPUT_DIR` | `bolt_lib.sh`, perf hook | Where instrumented libraries write `.fdata`. Symlinked from `$BOLT_WORK_DIR/fdata`, so it can be a host mount or shared filesystem. |
| `FDATA_INPUT_DIR` | `bolt_lib.sh`, `slurm_merge.sh` | Read profiles from here instead of `$BOLT_WORK_DIR/fdata` (`run_local.sh --profiles` sets it). |
| `BOLT_EXTRA_LIBS` | `bolt_lib.sh` | Extra absolute ELF paths to add to the in-scope set. |
| `BOLT_PARALLEL_JOBS` | `bolt_lib.sh` | Concurrent `llvm-bolt` instrumentation jobs. Default 1. |
| `BOLT_CLEAR_OFFSETS_FILE` | `bolt_lib.sh`, runtime | File recording `<lib> <hex offset>` of the BOLT clear routine, so the runtime can call it. |
| `TLLM_BOLT_CLEAR_COUNTERS` | runtime | `1` clears instrumentation counters after warmup. Inert otherwise. |
| `TLLM_BOLT_CLEAR_STRICT` | runtime | `1` raises instead of warning when the counters cannot be cleared. |
| `BOLT_LLVM_DIR` | perf hook, runtime | Staged LLVM toolchain; also where the runtime looks for `llvm-nm`. |
| `BOLT_LLVM_STAGE_DIR` | `stage_llvm_bolt.sh` | Where to unpack the LLVM release. Default `./.bolt-llvm`. |
| `LLVM_BOLT_VERSION` | all | Overrides the pin in `internal/llvm_bolt_version.sh` for a one-off run. |
| `TRTLLM_BOLT_PROFILES` | container images | Where the baked-in profile bundle lives. |
| `BOLT_PROFILE_REF` | `artifactory.sh`, `apply_latest.sh` | Pull one immutable bundle instead of `latest`. |
| `BOLT_PROFILE_PREFIX`, `BOLT_ARTIFACTORY_REPO` | `artifactory.sh` | Override the store path and repository. |
| `BOLT_SETUP_LIBS_ONLY` | `setup_env.sh`, `slurm_merge.sh` | Install the wheel for its on-disk `.so` files only; skip the runtime `tensorrt` import gate. |

Every step must run the **same** `llvm-bolt`: `.fdata` and `.yaml` are not guaranteed
stable across LLVM releases, and a mismatch does not fail — it silently produces a bad or
empty profile. That is why the version lives in one file that every caller, including the
Groovy, sources rather than interpolating.

## Tests

All of these are `cpu_only` and need no GPU:

```bash
pytest -m cpu_only tests/unittest/scripts/test_bolt.py \
                   tests/unittest/scripts/test_bolt_store.py \
                   tests/unittest/scripts/test_bolt_promote.py \
                   tests/unittest/scripts/test_bolt_fetch_verified.py \
                   tests/unittest/scripts/test_stage_llvm_bolt.py
```

They cover the logic that regresses silently: profile-name matching, wheel repack
preserving permission bits and compression, manifest workload selection, the store's read
and promote scripts (against stub helpers and loopback servers, so no request leaves the
host), and `llvm-bolt` staging across mirror failures.
