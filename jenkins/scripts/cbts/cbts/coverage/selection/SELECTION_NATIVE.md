<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# CBTS Native Coverage Selection (`--native-mode`)

Architectural design, core implementation challenges, engineering trade-offs, and known limitations
for C/C++/CUDA and build-file change-based test selection in Tier 2. Python-side selection:
`./SELECTION.md`. Collection side: `../collection/COLLECTION.md`.

---

## 1. Architecture Overview

### 1.1 Fundamental Tension & Five-Step Static Translation Pipeline

Building change-based test selection for C/C++/CUDA in TensorRT-LLM faces three fundamental constraints:

1. **Pre-Build Execution Timing**: CBTS runs in the pre-merge `Setup Environment` stage *before* CMake
   configures the build tree, *before* `compile_commands.json` exists, *before* Python code generators
   (`generate_kernels.py`) run, and *before* any `.cu`/`.cpp` file is compiled or linked.
2. **Cross-Language Observation Gap**: `TouchDB` is collected via Python 3.12 `sys.monitoring`
   (`PY_START`), which observes Python function frames only. C++ functions, CUDA kernels, nanobind
   property getters, and `torch.compile` (TorchDynamo) inlined FX graph nodes emit no Python frames
   during execution.
3. **Sub-Minute & Fail-Closed Contract**: Selection must finish within seconds (capped by a 90 s
   per-file and 120 s per-call deadline) and obey a strict **Sound / Fail-Closed** invariant: whenever
   a static boundary cannot be proven closed, decline and run the full test suite (`0` missed tests).

CBTS Native resolves this tension through a **five-step static translation pipeline** that maps every
changed native or build file to the closed set of Python entry points and `torch.compile` graph ops
that can reach it:

```text
[Residual Changed Files: cpp/**, CMakeLists.txt, *.cmake, .cu/.cuh/.cpp/.h, .a, .cubin.tar.zst]
   │
   ▼ Step 1: C/C++/CUDA Decomposition (native_change_analysis, native_scopes, native_macros, native_paste)
      • Classify path (analysed, modeling_v2, test_only, cubin_archive, prebuilt_archive, jit_source, unsupported)
      • Mask comments/literals & track #if/#elif/#else stacks → verify bracket balance → parse CppRegion & BindingStatement
      • Hunk diff → Seeds (function/member/type/var/macro), BindingEntries, IncludeChanges, MacroCalls, proxy seeds
   │
   ▼ Step 2: Checkout & Build Facts (native_checkout, native_cmake*, native_generators, native_jit*, native_prebuilt*, native_build*)
      • Static CMake evaluation (targets, sources, python_runs, configure_file, file(WRITE), --version-script)
      • Forward/reverse #include closures, deterministic in-memory _word_index, generator views
      • 4 C++ runtime JIT systems (XQA, trtllm-gen FMHA, DeepGEMM, fmha_v2) + Python cpp_extension/NVRTC sites
      • Post-merge Git LFS prebuilt symbol manifest (native_prebuilt_imports.json) & build records
   │
   ▼ Step 3: Reverse BFS Walk & Dead-Code Analysis (native_reference_index, native_dead_code)
      • Combine Step 1 + Step 2 into FileChangeFacts → BFS reverse walk over #include-visible files
      • Class-proxy bounding for high-frequency/protocol members + token-context filter (_valid_reference_site)
      • 5-gate hidden external-use & dead-code check (DeadCodeMixin) → NativeReach(entries, fallbacks, dead)
   │
   ▼ Step 4: Python Bridge & Receiver Filtering (native_bridge, native_listing, python_receivers)
      • Map BindingEntries (torch_op, torch_class, nanobind, extern_c, python_jit) to Python AST references
      • Filter TORCH_CLASS member calls by static receiver type (ReceiverIndex) and nanobind submodule scope
      • Classify hits into product consumers, read-only op registrations/listings, and 3-tier test references
   │
   ▼ Step 5: Selection, 0-Row Bounding & CLI/CI Reporting (native_selection, selector, tier, command/*)
      • 5-level consumer & 0-row function bounding chain + <compiled graph ops> companion cases
      • BorrowedCaptureDB cross-stage-family borrowing (enhanced) + 21 fail-closed decline categories
```

---

### 1.2 The `1 + N` Black-Box Fallback Model (`native_boxes.py`)

Instead of failing the entire PR whenever fine-grained symbol tracking hits a macro, template
instantiation, code generator, or CMake edit, the pipeline degrades locally to one of **8 explicit
black boxes** (`6 ENTRY_FALLBACK` + `2 TEST_FALLBACK`). Each box over-approximates its internal
edges by seeding or selecting its closed outer boundary. If a reference escapes the outer boundary
itself, the file declines (`Fail-Closed`):

| Box Class | Kind | Trigger Condition | Outer Boundary & Resolution |
|---|---|---|---|
| `BoundClass(class_name)` | `ENTRY_FALLBACK` | Constructor/destructor/type seed, template pass site, or generic member on a bound class | Expands in Step 3 to all whole-class `torch_class` and `nanobind` entries of `class_name`. |
| `BindingModule(path)` | `ENTRY_FALLBACK` | Helper function or macro inside a `TORCH_LIBRARY*` or `NB_MODULE` binding file | Expands in Step 3 to all `BindingStatement` entries registered in `path`. |
| `TemplateSite(path, line, callee)` | `ENTRY_FALLBACK` | Changed class/type passed as `<T>` into an external/third-party template call | Re-attributes line `path:line` and continues the Step 3 reverse walk from the caller region. |
| `CMakeDirectory(directory)` | `ENTRY_FALLBACK` | Non-noop edit in a subdirectory `CMakeLists.txt` | Seeds all declarations in targets owned by `directory` (or only added `set(SRCS)` files; removed sources decline). |
| `Macro(name, origin)` | `ENTRY_FALLBACK` | Unexpandable `#define` edit or bodyless macro | Re-attributes every line where `name` is referenced across `#include`-visible files. |
| `Generated(script, reason)` | `ENTRY_FALLBACK` | Seed word appears in a build-time Python code generator (`generate_kernels.py`, etc.) | Seeds all declarations in headers included by the generator's output files (`generated_view`). |
| `Mv2Owner(scope, namespace)` | `TEST_FALLBACK` | Any file under `tensorrt_llm/modeling_v2/` (`family:<dir>`, `target:<dir>`, or `shared`) | Directly maps in Step 5 to Python importers and `torch.ops.<namespace>` users of that subtree. |
| `ToolFile(path)` | `TEST_FALLBACK` | Helper module under `tests/`, `examples/`, or `scripts/` with 0 TouchDB rows | Statically walks one-hop Python importers (`tool_tests`) to find importing `test_*.py` / `conftest.py` files. |

---

### 1.3 Three Operating Modes (`off` / `enabled` / `enhanced`)

| Aspect | `off` (Default) | `enabled` (Strictly Sound) | `enhanced` (Sound + Repo Conventions) |
|---|---|---|---|
| **Native files (`cpp/**`, CMake)** | Declines in `coverage_preflight` (`non_python_residual`) — 100% identical to `main`. | Full 5-step static analysis + strictly sound bounds. | Full 5-step static analysis + 7 high-precision repo-convention extensions. |
| **Import-time consumer (`<module>` / class body)** | N/A | **Option E7**: Uses `db.tests_touching_file(cf)` (includes `<module>` & class-body rows recorded at import) + `library_load_changed=True` when `cf` has DB rows; declines (`native_python_module_reference`) if 0 rows. | Uses `_no_data_fallback(cf)` (`functions` policy, excluding import-time rows) + `library_load_changed=True`. |
| **0-row Python consumer function** | N/A (`file` fallback on changed `.py`) | Local + cross-module caller graph bounding + `_compile_compensation(cf)`, else `functions` fallback. | Skips 0-row functions unchanged since DB collection commit (`UNCHANGED_SINCE_DB`) and omits `_compile_compensation`. |
| **Untrusted / Ray stage shards** | Kept as `untrusted` | Kept as `untrusted` | `BorrowedCaptureDB`: passed tests on tainted/Ray shards borrow coverage from trusted stage families (excluding `CPU-*` lenders). |
| **Generic / dunder bound-class members** | N/A | Declines (`native_member_too_generic` / `native_member_protocol`) unless whole class is reached. | Degrades to `BoundClass` (`members_by_class=True`) and filters untyped `TORCH_CLASS` receivers by holder naming (`ReceiverIndex.held`). |
| **Added `#include <std>` & generator docstrings** | N/A | Full include-closure & string scan. | `std_includes_noop=True` and `drop_statements=True`. |

---

### 1.4 The 21 Fail-Closed Decline Categories

Every decline sets a machine-queryable `category` (`s_native_decline_category` in OpenSearch) and a
human-readable `limitation` reason:

| Step | Decline Category | Exact Trigger Condition |
|---|---|---|
| **Step 1 / 2** | `native_no_diff` | Missing diff, binary diff, or diff hunks do not match the checked-out file. |
| **Step 1 / 3** | `native_unparsable` | Unbalanced brackets/quotes in changed file or in a file reached during the reverse walk. |
| **Step 1 / 3** | `native_unsupported_file` | Unsupported file class (`conan.lock`, top-level `CMakeLists.txt`, unrecorded `.a`, unmodelled `.cubin`, or `PENDING_JIT_CALLERS` file). |
| **Step 1 / 3** | `native_preprocessor` | Global CMake forced includes (`-include` / PCH) or include guard removal. |
| **Step 1** | `native_unattributed` | Changed non-directive tokens outside any parsed declaration region, or free `operator` without a checkout type parameter. |
| **Step 3** | `native_too_broad` | Non-member seed in `STOPLIST` (`:stoplist:<name>`), step limit exceeded, or 90 s/120 s deadline expired (`:time`). |
| **Step 3** | `native_unreachable` | Unreached `must_reach` seed fails `hidden_use` (external namespace, generator, opaque/stale `.a`, linker script, protocol/external base), 0-entry reached seed, or `Mv2Owner` boundary escape. |
| **Step 4** | `native_member_too_generic` | Bound-class member in `PYTHON_NAME_STOPLIST` without whole-class reach in `enabled` mode. |
| **Step 4** | `native_member_protocol` | Dunder (`__...__`) member on a bound class without whole-class reach in `enabled` mode. |
| **Step 4** | `native_dynamic_lookup` | Unbounded `getattr(torch.ops.<ns>, expr)` / `eval` / `exec` / `lookup_op` where `possible_strings` cannot resolve a finite pattern set. |
| **Step 4** | `native_tool_unbounded` | `ToolFile` under `tests/`, `examples/`, or `scripts/` imported by non-test helper modules that cannot be bounded in one hop. |
| **Step 5** | `native_python_unparsable` | Missing or syntactically invalid Python consumer file. |
| **Step 5** | `native_python_module_reference` | Import-executed consumer (`<module>` or class body) in a product module with 0 TouchDB rows. |
| **Step 5** | `native_python_lambda` | Consumer sits inside a `lambda` or generator expression that is not synchronously consumed in place. |
| **Step 5** | `native_python_closure` | Consumer sits inside a `<locals>` closure on a DB without closure rows (`not db.records_closures`). |
| **Step 5** | `native_zero_touch_consumer` | Changed 0-row consumer file whose callers cannot be bounded to recorded TouchDB functions. |
| **Step 5** | `native_compile_anchor` | Reached `torch_op` entry when no test in the DB entered the compilation backend (`anchor == set()`). |
| **Step 5** | `native_unregistered_test` | Direct test-tree reference to a `tests/...` path that matches no registered `nodeid` in `test-db`. |
| **Step 5** | `native_library_load` | `library_load_changed=True` (global initializer, binding block, CMake/cubin/archive edit), but the impacted test set has 0 GPU stage tests. |
| **Step 5** | `native_no_db` | `CoverageSelector.decide()` invoked without an open `TouchDB`. |
| **Step 5** | `native_error` | Unexpected `GitError`, `SubprocessError`, `OSError`, or parser invariant error caught by the top-level safety net. |

---

## 2. Core Design & Implementation Challenges and Architectural Choices

The design of CBTS Native is shaped by **6 major categories (16 specific challenges)** inherent to
TensorRT-LLM's hybrid C++20/CUDA/CMake/Python codebase. For each challenge below, we document the
concrete repository manifestation, the **current architectural choice**, and **why alternative
designs were rejected**.

---

### Category I: Build System & Hybrid Compilation (`Step 2` & `Step 3`)

#### Challenge 1.1: Turing-Complete CMake & Subdirectory Target Mapping
- **Problem & Repo Manifestation**: TensorRT-LLM has ~90 `CMakeLists.txt` and `*.cmake` files using
  variable splicing (`set(SRCS ...)`), architecture-conditional sources, custom target macros
  (`add_th_common_family` across 68 `thop/` files), and linker version scripts (`--version-script=`).
  When a PR edits a `CMakeLists.txt` (e.g., `#19626` `6bfc3ad499` in `trtllmGenKernels/fmha/CMakeLists.txt`
  or `#19682` `7fe1dd2ba6` adding `RoutingCustomSmallToken.cu` in `moe/trtllmGen/CMakeLists.txt`),
  there is no C++ function body diff.
- **Current Architectural Choice (`native_cmake.py` & `native_cmake_change.py`)**:
  1. **Static Over-Approximating Evaluator (`CMakeBuild.from_checkout`)**: Parses all CMake files into
     `CMakeCommand` streams (preserving `[=[...]=]` bracket content and setting `forced_includes=True`
     if any CMake file is unparsable), tracks directory-scoped variables, and extracts `CMakeTarget`
     source sets, `python_runs`, `configure_file`, `file(WRITE|GENERATE)`, and `--version-script=` paths.
  2. **Two-Level Diff Analyzer (`cmake_change` & `cmake_box`)**:
     - *Level 1 (`cmake_change`)*: Normalizes commands; reordering a `set()` command without duplicates is treated as
       `no_op` **only** when every argument has a native source suffix (`.cpp`, `.cu`, `.cc`, `.c`,
       `.h`, `.cuh`) and no order-sensitive command (`list()`, etc.) is present, ensuring flag-order changes (`set(FLAGS -O3 -O0)`) are never ignored.
     - *Level 2 (`cmake_box`)*: If only `set()` source lists added files (`non_set_post == non_set_pre`,
       `post_subs == pre_subs`, and no source was removed), seeds **only the added source files (`diff_srcs`)**;
       otherwise degrades to `CMakeDirectory(directory)` (seeding all non-test target sources and
       cubins in that directory) with `library_load_changed=True`. Top-level `cpp/CMakeLists.txt`
       edits decline as `native_unsupported_file`.
- **Why Alternatives Were Rejected**:
  - *Rejected*: Deleting `set(SRCS)` diff bounding (`diff_srcs`) and always seeding the entire
    subdirectory. In `#19682` (`7fe1dd2ba6`), seeding all files in `moe/trtllmGen/` blows the 90 s
    reverse-walk budget (`native_too_broad`), losing 114/155 safe skips.
  - *Rejected*: Requiring a full 837-line `compile_commands.json` post-merge scanner in Phase 1,
    which exceeds the code-complexity budget whereas static `CMakeBuild` + `CMakeDirectory` achieves
    0 missed tests across all 211 PRs.

#### Challenge 1.2: Build-Time Python Code Generators (`generate_kernels.py`)
- **Problem & Repo Manifestation**: Scripts like `cutlass_kernels/python/generate_kernels.py` and
  `fmha_v2/setup.py` generate hundreds of `.cu`/`.h` kernel instantiations into `cpp/build/` during
  compilation. Ignoring them would miss callers of headers included only by generated `.cu` files;
  conversely, matching every English word inside `generate_kernels.py` (such as `"run"`, `"a"`,
  `"A"`, `"set"`) caused the `S7f` baseline to pull in `CollectiveMmaSm100WeightOnly::ArchTag` and
  fail 23 C++ PRs (e.g., `#19780` `a81da8a5a8`).
- **Current Architectural Choice (`native_generators.py` & `NativeCheckout.generated_view`)**:
  1. Extract string-literal identifier words (`python_string_words`, dropping docstrings in `enhanced`)
     and `#include` targets written by each generator (`written_includes`).
  2. Compute the transitive header closure `generated_view(site)` reachable from those `#include`s:
     **a seed can trigger `Generated(script)` only if its declaring header lies inside
     `generated_view(site)`** AND its enclosing class hierarchy (`seed.class_name`, including nested
     types like `EagerMoeWorkspaceScope::Entry` in `#19981`) intersects `site.words`.
  3. Combined with Step 3's **Class Proxy** (searching `FusedMHARunnerV2` instead of `.run`), short
     member names never collide with generator string literals.

#### Challenge 1.3: Git LFS Prebuilt Libraries (`.a`) & `*.cubin.tar.zst` Archives
- **Problem & Repo Manifestation**: Prebuilt archives (`libTrtLlmGen*.a`) and **10,698**
  `*.cubin.tar.zst` files (e.g., **8,078 cubins** changed in a single PR `#20054` `8fb3037883`) exist
  in the git checkout only as 3-line Git LFS pointer files. Moreover, `.a` archives both export C++
  interfaces (`T`) and call back into checkout symbols (`U`).
- **Current Architectural Choice (`native_prebuilt.py` & `native_selection.py`)**:
  1. **SHA-256 `oid`-Indexed Prebuilt Manifest (`native_prebuilt_imports.json`)**: Post-merge CI runs
     `nm` on LFS archives and records `undefined` and `interface` symbols keyed by LFS SHA-256 `oid`.
     In Step 3, if a changed checkout symbol appears in a library's `undefined` set, its exported
     `interface` symbols are queued into the BFS walk (unlocking `#19960` and `#20030`); if the `.a`
     is unrecorded or stale (`result.loaded and oid`), `hidden_use` fails closed.
  2. **Per-Directory Cubin Grouping**: `native_selection.py` groups all changed `.cubin.tar.zst` (and
     `fmha_v2` `JIT_SOURCE`) files by parent directory so `#20054` executes **1** reverse walk
     instead of 8,078, mapping to `FusedMHARunner` in 25 s and skipping 136/140 cases.

#### Challenge 1.4: Out-of-Checkout Third-Party Headers (`cutlass`, `ATen`, `nanobind`)
- **Problem & Repo Manifestation**: Checkout code passes custom structs (e.g., `struct Params`) as
  template arguments to `cutlass::gemm::kernel::GemmUniversal<Params>` whose body lives outside `cpp/`
  in `3rdparty/cutlass`, or declares extensions inside `namespace cutlass_extensions` / `cutlass_kernels`.
- **Current Architectural Choice (`native_dead_code.py`)**:
  1. **`TemplateSite` Black Box (`passed_sites`)**: Scans `#include`-visible files for `<...>`
     template argument lists containing `seed.class_name`; when passed to an external template,
     emits `TemplateSite(path, line, callee)` so the Step 3 walk continues from the instantiating
     checkout function without needing to parse `3rdparty/cutlass`.
  2. **Scoped Third-Party Namespace & Base-Class Guards (`_external_scope` & `_third_party_caller`)**:
     Only unreached `must_reach=True` primary seeds can trigger `native_unreachable` on external
     namespaces or unknown base classes, and repo-owned `cutlass_*` (`cutlass_extensions`,
     `cutlass_kernels`) namespaces plus passive STL containers (`array`, `vector`, `span`,
     `aligned_struct`) are exempted from third-party callback declines.

---

### Category II: C/C++ Preprocessor & Macros (`Step 1` & `Step 3`)

#### Challenge 2.1: Conditional Compilation (`#if / #elif / #else`) Breaking Brace Balance
- **Problem & Repo Manifestation**: Headers frequently open `namespace foo { struct Bar {` in an
  `#if` branch and reopen `namespace foo { struct Bar {` in `#else`, sharing a single closing `}; }`.
  Keeping all branches doubles `{` braces and breaks parsing; keeping only `#if` drops declarations
  inside `#else` (e.g., `#19610` `a4390ca755`).
- **Current Architectural Choice (`mask_cpp` & `parse_cpp`)**:
  - `mask_cpp` tracks a `cond_stack` of `#if/#elif/#else` spans: it parses all branches together first
    if brackets balance; when `#elif`/`#else` duplicates braces, `mask_cpp` blanks lines inside
    non-first branches (`any(len(b) > 1 for b in cond_stack)`, recorded in `alternate_lines`) so the
    primary structure balances.
  - If a diff line lands on an `#if`/`#elif` directive itself, `conditional_bound` expands the line
    set to the entire `#if ... #endif` chain across all branches.

#### Challenge 2.2: Multi-Line `#define`s, In-Body `#pragma`s, `NB_MAKE_OPAQUE`, and `##` Token Pasting
- **Problem & Repo Manifestation**:
  1. Edits on continuation lines of multi-line `#define TRY_LAUNCH(...) \` (`#18485` `compressorKernels.cu:777`)
     or `#pragma unroll 2 -> 4` inside kernel bodies (`#19425`, `#19682`, `#19251`) sit on `cf.pp_lines`.
  2. Namespace-level macro calls like `NB_MAKE_OPAQUE(std::vector<...>)` have no `{}` or `;`.
  3. Token-pasting macros (`#define DEF_OP(x) void run_##x()`) synthesize identifiers invisible to
     literal `git grep`.
- **Current Architectural Choice (`native_change_analysis.py`, `native_macros.py`, `native_paste.py`)**:
  1. In `line_change`, preprocessor lines walk backward over `\`-terminated lines before matching
     `DEFINE_RE` (so continuation edits seed `Seed(macro_name, SEED_MACRO)`), and non-`#include`/`#define`/`#undef`
     directives (`#pragma`, `#error`) fall through to `cf.regions` to seed their enclosing function.
  2. Function-like and object-like macros are expanded inline (`native_macros.py::expand`) or boxed
     into `Macro(name, origin)` / `BoundClass` (for `NB_MAKE_OPAQUE`).
  3. `NativeCheckout._all_paste_macros` pre-indexes every `##` macro into prefix/suffix regexes
     (`PasteMacro.produces`), wired into `DeadCodeMixin._code_use` via `_build_declaring(seed)` to
     connect pasted symbols back to their defining macro headers.

#### Challenge 2.3: Transitive `#include` Edits & Forced Includes
- **Current Architectural Choice**: If any CMake file sets `-include` or PCH (`forced_includes`),
  Step 3 declines with `native_preprocessor`. Otherwise, `preprocessed_facts` attributes an
  `#include` edit to all declarations appearing *after* the `#include` line in that file and in all
  files that transitively include it (`including_lines`). In `enhanced` mode, added/moved standard
  library `#include <...>` directives are treated as `no_op` (`std_includes_noop`).

---

### Category III: C++ Compile-Time & Runtime Implicit Bindings (`Step 1` & `Step 3`)

#### Challenge 3.1: Implicit Calls (Constructors, Free Operators, Template Specializations, RAII/ADL)
- **Problem & Repo Manifestation**: Call sites never spell the name of a constructor, destructor
  (`ScratchSlotLock::~ScratchSlotLock` / `unlock` in `#20212`), free `operator<<`, exception
  translator, or `nanobind::detail::type_caster<T>` specialization (`customCasters.h`).
- **Current Architectural Choice (`region_seeds` & Class Proxy)**:
  - **Four Proxy Seed Rules (`native_change_analysis.py:1395–1455`)**:
    1. *Constructors / destructors / member operators* $\to$ `Seed(class_name, SEED_TYPE)`.
    2. *Free `operator*` overloads (`must_reach=True`)* $\to$ extract non-stoplist PascalCase parameter
       types (`len(w) > 1`) as `Seed(param_type, SEED_TYPE)` proxy seeds; if a free `operator` has
       only built-in parameter types, `line_change` declines with `native_unattributed`.
    3. *Exception translators (`register_exception_translator`)* $\to$ extract the caught exception
       type as `SEED_TYPE`.
    4. *External template specializations (`Specialization`)* $\to$ extract checkout argument types
       as `SEED_TYPE`.
  - **Protocol & High-Frequency Member Class Proxy (`native_reference_index.py:480–510`)**:
    Members in `PROTOCOL_MEMBER_NAMES` / `LANGUAGE_PROTOCOL_MEMBERS` (`unlock`, `lock`, `run`, `get`,
    `set`, `begin`, `end`, etc.) degrade to tracking their enclosing class (`SEED_TYPE` + `BoundClass`).

#### Challenge 3.2: Runtime Polymorphism (`vtable`) & Type Aliases (`using`)
- **Problem & Repo Manifestation**: A method defined on base class `GenericLlmRequest` is invoked on
  derived class `LlmRequest` (`req.getNumTokens(0)` in `kvCacheManager.cpp:2487`) or bound via a
  `using` alias (`using GenLlmReq = GenericLlmRequest<...>; .def("get_num_tokens", &GenLlmReq::getNumTokens)`
  in `nanobind/batch_manager/bindings.cpp:97`).
- **Current Architectural Choice (`_class_hierarchy` & `_valid_reference_site`)**:
  - `_class_hierarchy(cls)` performs an upward BFS over `_type_definitions` to collect all transitive
    base classes.
  - In `_valid_reference_site`, receiver checks test `self._class_hierarchy(var_type).isdisjoint(hierarchy)`
    (so both `Base` and `Derived` match when their base sets overlap) and exempt `no_linkage` type
    aliases (`using` / `typedef`) on both `.` / `->` and `::` qualifiers.
  - *Why downward all-repo derived-class scanning per site was rejected*: Scanning all derived classes
    globally per token hit caused 90 s timeouts on `#19981`; `isdisjoint` between upward base closures
    achieves the exact same soundness in $O(1)$ cached time.

#### Challenge 3.3: Short/High-Frequency Names & Namespace Aliases (`tk::`)
- **Problem & Repo Manifestation**:
  1. Unqualified words like `T`, `a`, `run`, `set`, `size` appear in hundreds of files.
  2. Conversely, ~30 `cpp/tensorrt_llm/thop/*.cpp` files define `namespace tk = tensorrt_llm::kernels;`
     and call `tk::invokeIndexerKCacheGather(...)` (`#20190` `e30418f343`, `#20477` `72cd8b57a3`,
     `#21105` `63c0ef23be`, `#18485`, `#19719`, `#19960`, `#19988`).
- **Current Architectural Choice (4-Layer Anti-Collision Defense + Namespace-Alias Support)**:
  1. **Non-Member `STOPLIST`**: Primary `must_reach=True` non-member seeds in `STOPLIST` decline
     immediately (`native_too_broad:stoplist`), while secondary `must_reach=False` box-expansion
     seeds skip non-member stoplist noise words.
  2. **Class Proxy**: High-frequency member names search their enclosing class name instead.
  3. **Token-Context Filter (`_valid_reference_site`, `native_reference_index.py:715–780`)**:
     - For `SEED_MEMBER`: Rejects bare words inside free functions (`not enclosing_classes`), bare
       words inside disjoint classes, and `x.m` / `x->m` where `ScopeIndex.local_type_at(line, x)`
       resolves to a disjoint class.
     - For `SEED_FUNCTION`: Rejects `.f` / `->f` member calls and template closers `>::f` / `>>::f`,
       **while accepting `prev2_tok::f` namespace-alias calls (`tk::invoke...`)** as long as the file
       is in the header's `#include` visibility closure and references the namespace or header.
     - **0-Entry Defense-in-Depth (`native_selection.py:454–464` & `_step_seed`)**: Bodyless header
       forward prototypes do not set `reached_any=True`, and any file whose `must_reach` non-macro
       seeds finish with `0 entries`, `0 boxes`, and `0 dead` seeds declines as `native_unreachable`.
  - *Why deleting `_valid_reference_site` (`725–762`) was rejected*: Removing `SEED_MEMBER` context
    filtering re-triggers the `generate_kernels.py` / `ArchTag` common-chain explosion and causes 90 s
    timeouts across 6+ narrowed C++ PRs (`#19251`, `#19425`, `#19682`, `#19780`, `#19873`, `#20212`).

---

### Category IV: Runtime JIT Compilation & `.so` Load-Time Initialization (`Step 2`, `Step 3`, `Step 5`)

#### Challenge 4.1: C++ NVRTC / nvJitLink / PTX Runtime Compilation
- **Problem & Repo Manifestation**: Kernel headers under XQA JIT, trtllm-gen FMHA, DeepGEMM, and
  `fmha_v2` are compiled at runtime via NVRTC or loaded from embedded cubins rather than `#include`d
  by normal `.cpp` translation units.
- **Current Architectural Choice (`native_jit.py`)**:
  - Explicitly models the 4 C++ JIT systems (`xqa_jit`, `trtllm_gen` scoped to
    `cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/` with hosts `fmhaRunner.{cpp,h}`, `deep_gemm`,
    and `fmha_v2` with `_include_closure_sources`), mapping edits in their source trees directly to
    their host runner `entry_seeds`.
  - Any file registered in `PENDING_JIT_CALLERS` (or calling `nvrtcCreateProgram` / `nvJitLinkCreate`
    outside the 4 modelled systems) carries `sys.limitation` and fails closed in `file_change_facts`
    with `native_unsupported_file`.

#### Challenge 4.2: Python Runtime Compilation (`cpp_extension`) & `.so` Load-Time Initializers
- **Current Architectural Choice (`native_python_jit.py` & `library_load_changed`)**:
  - `find_python_compile_sites` scans Python ASTs for `cpp_extension.load` / `load_inline`, CuPy
    `RawKernel`, and NVRTC calls, resolving `sources=` keyword arguments (with `Mv2Owner` fallback
    when paths are dynamic such as `os.path.join` in `minimax_m3`).
  - Edits touching C++ dynamic initializers, `TORCH_LIBRARY` / `NB_MODULE` registration blocks,
    CMake targets, or cubin/prebuilt archives set `library_load_changed = True`. Step 5 enforces that
    `imp.tests` (when `imp.tests` or `imp.entries` is non-empty) contains **at least one non-`CPU-`
    GPU stage test** (`native_library_load`), guaranteeing the rebuilt `.so` is `dlopen`-tested on GPU.

---

### Category V: Cross-Language Dynamic Bindings & Python Semantics (`Pre-1`, `Step 4`, `Step 5`)

#### Challenge 5.1: Five Binding Mechanisms, `ReceiverIndex` & `NB_OVERRIDE` Trampolines
- **Problem & Repo Manifestation**:
  1. Five distinct binding kinds coexist: `TORCH_OP`, `TORCH_CLASS`, `NANOBIND`, `EXTERN_C`, and
     `PYTHON_JIT`.
  2. Nanobind properties (`.def_prop_ro("enabled", ...)` in `#20212`) execute on attribute loads
     (`mgr.enabled`) without parentheses, and chained assignments (`req.sampling_config.top_k = 5`)
     invoke the intermediate C++ getter `sampling_config`.
  3. Python classes subclass nanobind classes (`class LlmRequest(bindings...LlmRequest)` in
     `llm_request.py:965`) and call base methods via `super().create_serialized_result()`.
  4. C++ `Py*` trampoline classes use `NB_OVERRIDE_PURE` to forward virtual calls, creating false
     self-reference cycles if treated as callers.
- **Current Architectural Choice (`native_bridge.py` & `python_receivers.py`)**:
  - ` _step_seed` skips `NB_OVERRIDE` lines inside `Py*` trampoline classes.
  - `_class_binding_statement` matches multi-line `.def(\n "allgather", ...)` and `\binit\s*<` across
    the full statement text.
  - `PythonBridge` scopes nanobind entries by submodule (`NANOBIND_SUBMODULE_DIRS`, e.g. isolating
    `thop.attention` from `batch_manager`), skips type annotations (`_in_type_annotation`), and
    retains intermediate `ast.Load` attributes on `a.b.c = val`.
  - `ReceiverIndex._classify_expr` returns `None` (unknown/keep) for `super()` and only emits
    `pymethod:<path>:<Class>` when `not mod.classes[cname].bases` (so Python subclasses of nanobind
    classes are never falsely excluded).

#### Challenge 5.2: Dynamic `getattr`, Read-Only Registrations (`I3`), In-Place Generators & Import-Time Consumers (Option E7)
- **Current Architectural Choice**:
  1. **Dynamic Lookup Resolution (`possible_strings`)**: Statically evaluates constants, default args,
     intra-module call args, `@pytest.mark.parametrize` tables, and f-strings (`HOLE` wildcard).
     `reads_registrations_only` (`native_listing.py`) rejects `eval`, `exec`, `lookup_op`, and
     non-`only_tested` `getattr`.
     *(Why adding `"ops"` to `search_words` was rejected: `"ops"` matches 2,542 Python files, causing
     AST cache thrashing and false-positive dynamic-lookup hits in `test_cute_dsl_moe.py:3497`.)*
  2. **Read-Only Registration & Schema Listing Exemption (Solves `I3`)**: Ignores `@register_fake`
     bodies and marks dict-key registrations (`compilation/utils.py::inplace_info`) as `registration`
     and schema inspections (`_jit_get_all_schemas`) as `listing`. When `reach.kernel_only()` holds
     (change only touches `.cu`/`.cuh` kernel implementations), Step 5 skips `registration` and
     `listing` sites (`0` tests, saving 25 compile tests on `#19830`).
  3. **Synchronous In-Place Deferred Bodies (`deferred_lines`)**: Recognizes generator expressions
     and lambdas consumed immediately in place by `tuple/list/set/dict/sum/any/all/min/max/sorted`,
     **list/set/dict comprehensions (`ast.comprehension.iter`)**, `np.fromiter`, `checkpoint_restore`,
     `if_generate`, and `self._run_on_leader(lambda: ...)` — attributing them to their enclosing
     function instead of declining with `native_python_lambda` (unlocking 10 PRs in the 110-PR set!).
  4. **Option E7 for Import-Executed Consumers (`<module>` & Class Bodies, `native_selection.py:638–654`)**:
     Because `pystart.py` records `(test, cf, "<module>")` and `(test, cf, "<ClassName>")` via
     `PY_START` whenever a test process imports `cf`, `db.tests_touching_file(cf)` is a **sound
     upper bound** of all instrumented tests that import `cf`. Thus, when `qual in import_executed_qualnames(source)`
     in `tensorrt_llm/**` and `db.file_has_touch_rows(cf)` is True:
     - `enabled` mode uses **`db.tests_touching_file(cf)` + `library_load_changed = True`** (100%
       sound module-level degradation, preserving `#20894` `+345` skips and 5 `kv_cache_manager_v2` PRs);
     - `enhanced` mode uses **`_no_data_fallback(cf)` (`functions` policy) + `library_load_changed = True`**;
     - If `not db.file_has_touch_rows(cf)`, both modes decline with `native_python_module_reference`.

#### Challenge 5.3: `torch.compile` (Dynamo) Bytecode Tracing Swallowing Python Frames (`I2`)
- **Problem & Repo Manifestation**: `@torch.compile` traces Python functions into FX graphs once and
  executes compiled artifacts without firing `PY_START` on the original Python functions.
- **Current Architectural Choice (`compiled_ops.py`, `pystart.py`, `_add_compiled_op_tests`)**:
  - Hooks both `OutputGraph.call_user_compiler` and `Backend.__call__` during coverage collection to
    extract `gm.graph.nodes` (`call_function` ops) into companion DB rows `<nodeid>::<compiled graph ops>`
    (plus `<any backend>` and `<unreadable graph>` markers).
  - In Step 5 (`_add_compiled_op_tests`), when `db.records_compiled_ops` is True, selects
    `db.tests_touching_compiled_ops(ops | {UNREADABLE_GRAPH}) | (anchor - db.tests_touching_compiled_ops({ANY_BACKEND}))`
    (handling both pure new DBs and mixed old/new shard DBs); on legacy DBs (`records_compiled_ops == False`),
    falls back to `anchor` (`COMPILE_TRACED_ANCHOR = Backend.__call__`).

---

### Category VI: Repository Scale, Performance Engineering & CI Blind Spots (`All Steps`)

#### Challenge 6.1: Sub-Minute Scaling Across 1,466 C++ Files & 8,070 Python Files
- **Current Architectural Choice**:
  1. **Search-Space Funnel & Deterministic `_word_index` (`native_checkout.py:515–536`)**:
     - First narrows candidate files via the reverse `#include` closure `visible_from(declaring)`.
     - Builds a single lazy in-memory inverted word index `_word_index` over `sorted(self.tracked_files)`
       (covering `cpp/tensorrt_llm/`, `cpp/include/`, `cpp/kernels/fmha_v2/`, and `modeling_v2/`),
       replacing hundreds of `git grep` subprocesses with **0 subprocesses** and $O(1)$ set lookups.
  2. **Empirically Calibrated AST Cache (`@lru_cache(maxsize=512)`)**:
     - Each cached `python_receivers.Module` occupies **`340.6 KB`** (`_parsed_scopes` occupies
       **`266.0 KB`**).
     - Across all 211 PRs, 82.6% of C++ PRs scan $W \in [2, 512]$ candidate Python files. Setting
       `maxsize=64` caused Bélády cyclic cache thrashing (+115% duplicate `ast.parse` calls) whenever
       a `BindingEntry` loop scanned $>64$ files; setting `maxsize=2048/4096` consumed 0.7–1.4 GB per
       worker and triggered multi-process OOMs on 15 GiB hosts.
     - **`maxsize=512`** caps single-process AST cache memory at **~174 MB** while achieving an
       **`84.3%` cache hit rate** (`165,270 / 196,057` hits) with zero OOMs.
  3. **Three-Tier Test-Tree Resolution (`native_bridge.py::_resolve_test_paths`)**:
     - *Tier 1*: Queries `recorded_tests(path, line)` in `TouchDB` for exact test function rows.
     - *Tier 2*: Maps `test_*.py` / `conftest.py` directly to `test-db` entries.
     - *Tier 3*: Wraps 0-row helper files under `tests/` into `ToolFile(path)` and resolves one-hop
       importers (`tool_tests`; if no test imports the dead helper script, it safely contributes
       `set()` per design doc `06-step4` §4).
  4. **Early-Stop & Deadlines**: Stops after `NATIVE_DECLINES_TO_STOP = 3` declined files and enforces
     a 90 s per-file / 120 s per-call `Deadline`.

#### Challenge 6.2: CI Collection Blind Spots (`U1`, `A1`, `T1`, `T2`) & `BorrowedCaptureDB`
- **Problem & Repo Manifestation**: Even when a C++ PR maps to 1–5 impacted cases, ~73% of pre-merge
  test entries on Build 3063 cannot be skipped in `enabled` mode due to non-C++ CI factors:
  - `U1` (~32.2% of cases): `DGX_B200-PyTorch` and `B300-PyTorch` run via `sbatch` where
    `L0_Test.groovy::uploadResults()` uploads test results before pulling `.cbtscov` files, leaving
    B200/B300 uninstrumented in the DB.
  - `A1` (~27.9% of cases): `CPU-Generic-arm/x86` stages always run because CPU unit tests inspect
    source files statically (`ast.parse` / `inspect.getsource`) without executing product functions.
  - `T1` / `T2` (~4% of cases): Subprocess exit taint (`subscriber_confirmed_dead` from `SIGKILL`ed
    `trtllm-serve` / MPI workers) and uninstrumented Ray actor workers (`H100_PCIe-PyTorch-Ray`).
- **Current Architectural Choice (`BorrowedCaptureDB`, `native_selection.py:82–155`)**:
  - In `enhanced` mode, if `<bad_stage>/<nodeid>` passed (`not in unpassed_tests()`) and is only
    untrusted due to incomplete capture (`T1`/`T2`), and the exact same `<nodeid>` has complete,
    trusted coverage on at least one **non-`CPU-*` GPU stage family (`good_fams`)**, `BorrowedCaptureDB`
    borrows that coverage and wakes `<bad_stage>/<nodeid>` iff a lender in `good_fams` is impacted.
  - `CPU-*` stages (`ALWAYS_RUN_STAGE_PREFIX`) are explicitly excluded from `good_fams` because CPU
    stages run with `-m cpu_only` while GPU stages run with `-m 'not cpu_only'`.

---

## 3. Evolution Contract Guards & Conservative Static Boundaries

### 3.1 Repository Evolution Contract Guards (`--fix`)

CPU unit tests in `tests/unittest/scripts/cbts/test_native_selection.py` guard three repository/upstream
contracts and print a one-command `--fix` auto-repair when an upgrade shifts them:

1. **PyTorch Dynamo / `Backend.__call__` Compiled-Graph Handoff** (`compiled_ops.py`):
   - Check / Auto-repair: `PYTHONPATH=jenkins/scripts/cbts python3 -m cbts.coverage.collection.compiled_ops [--fix]`
2. **`nanobind` Submodule Directory Table (`NANOBIND_SUBMODULE_DIRS`)** (`native_change_analysis.py`):
   - Check / Auto-repair: `PYTHONPATH=jenkins/scripts/cbts python3 -m cbts.coverage.selection.native_change_analysis [--fix]`
3. **C++ Runtime JIT Compiler Callers (`PENDING_JIT_CALLERS`)** (`native_jit.py`):
   - Check / Auto-repair: `PYTHONPATH=jenkins/scripts/cbts python3 -m cbts.coverage.selection.native_jit [--fix]`

---

### 3.2 Intentional Conservative Boundaries (Where Static Analysis Stands Down)

To guarantee zero missed tests without running a full C++ compiler or preprocessor, the selector
intentionally enforces five conservative boundaries:

| Boundary | Category / Rule | Current Behavior |
|---|---|---|
| **1. Widely-Included Core Headers & Stoplist Identifiers** | `native_too_broad` | Edits to foundational headers included across hundreds of translation units (e.g., `iTensor.h`, `cudaUtils.h`, `assert.h`, `kvCacheManager.h`, `executor.h`) or top-level identifiers in `STOPLIST` are cut off by the 90 s per-file / 120 s per-call deadline (`:time`) or `:stoplist` guard. |
| **2. Top-Level CMake & Dependency Locks** | `native_unsupported_file` | Edits to root `cpp/CMakeLists.txt`, `cpp/tensorrt_llm/CMakeLists.txt`, shared `cpp/cmake/modules/*.cmake`, `3rdparty/`, or `conan.lock` can alter global compiler flags or link graphs across all targets and therefore decline outside `cmake_box`. |
| **3. External Namespaces, Unknown Base Classes & Linker Exports** | `native_unreachable` | Primary `must_reach` seeds declared inside non-`cutlass_*` external namespaces (`cutlass::gemm::*`, `nvinfer1::*`, `c10::*`), inheriting from unknown third-party base classes (`_third_party_caller`), or matched by linker version scripts (`_linker_export_use`) decline conservatively. |
| **4. Function Overload Arity & `auto` Local Variables** | Over-approximation in Step 3 | `_step_seed` and `_valid_reference_site` match functions by identifier name and namespace/class hierarchy across all parameter arities, and `ScopeIndex.local_type_at` returns `None` for `auto` local variables so untyped call sites are conservatively retained. |
| **5. Whole-Class Member Expansion Cap (`len(entry_list) <= 8`)** | Over-approximation in Step 4 | In `native_bridge.py:265`, whole-class `NANOBIND` and `TORCH_CLASS` entries expand into individual member entries when `len(entry_list) <= 8` and match by class/submodule when $>8$ entries are reached, bounding bridge latency on module-wide fallbacks. |
