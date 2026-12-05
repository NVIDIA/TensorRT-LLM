(build-from-source-linux)=
(build-from-source)=

# Build from Source

Building from source is mostly intended for developers who wish to modify, customize, and contribute to TensorRT LLM. If you only need to run TensorRT LLM, use the [Installation Guide](installation-guide) instead.

## Prerequisites

Use [Docker](https://www.docker.com) to build and run TensorRT LLM. Instructions to install an environment to run Docker containers for the NVIDIA platform can be found [here](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html).

TensorRT LLM uses git-lfs, which needs to be installed in advance:

```bash
sudo apt-get update && sudo apt-get -y install git git-lfs
git lfs install
```

## Step 1: Clone the Repository

```bash
git clone https://github.com/NVIDIA/TensorRT-LLM.git
cd TensorRT-LLM
git lfs pull
```

## Step 2: Pull the Development Container

Pull the pre-built TensorRT LLM `devel` container from NGC. Replace `x.y.z` with the desired version. Browse the [available tags on NGC](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/tensorrt-llm/containers/devel/tags) to find the latest release.

```bash
docker pull nvcr.io/nvidia/tensorrt-llm/devel:x.y.z
```

## Step 3: Start the Container

From the repository root, start a development container with the source tree mounted into it.

```bash
docker run --rm -it \
        --ipc=host \
        --ulimit memlock=-1 --ulimit stack=67108864 \
        --gpus=all \
        --volume <path_to_tensorrt_llm_on_host>:<path_to_tensorrt_llm_in_container> \
        --workdir <path_to_tensorrt_llm_in_container> \
        nvcr.io/nvidia/tensorrt-llm/devel:x.y.z
```

```{admonition} Note on Docker flags
:class: dropdown note
- `--ipc=host` is required to avoid `Bus error (core dumped)` when running TensorRT LLM inside the container.
- `--ulimit memlock=-1` allows unlimited locked memory, which is needed for GPU workloads.
- `--ulimit stack=67108864` sets the stack size to 64 MB to prevent stack overflows in deeply nested C++/CUDA code paths.
```

## Step 4: Build TensorRT LLM

Once inside the container, build TensorRT LLM from source using `scripts/build_wheel.py`. Run `python3 ./scripts/build_wheel.py --help` for the full list of options.

### Typical development build

Build the C++ code, skip wheel packaging, and use symlinks so that changes are reflected immediately. Then install in editable mode for Python development.

```bash
python3 scripts/build_wheel.py --use_ccache -a "90" --skip_building_wheel --linking_install_binary
pip install -e .
```

Key flags used above:

| Flag | Purpose |
|------|---------|
| `--use_ccache` | Use ccache for faster incremental rebuilds |
| `-a "90"` | Build only for a specific GPU architecture (e.g. Hopper). Reduces compile time significantly. See [Supported Hardware](../supported-hardware.md) for values. |
| `--skip_building_wheel` | Skip `.whl` packaging -- only needed for distribution, not development |
| `--linking_install_binary` | Symlink built libraries instead of copying them |
| `pip install -e .` | Editable install so Python changes take effect without reinstalling |

`-a` (`--cuda_architectures`) lists the **exact** GPU architectures the build supports, as plain
SM numbers separated by `;` (for example `"90;100"`). Each listed architecture is built with its
fully optimized kernels; an architecture that is not listed is not supported by the build, even if
it could run some kernels through family compatibility (for example, an SM 100 only build does not
support SM 107). Do not add `-real`, `a` or `f` suffixes: the build picks the right variant for
every architecture and warns about suffixed entries. Without `-a`, all supported architectures are
built.

### Other common options

| Flag | Purpose |
|------|---------|
| `--clean` | Clean the build directory before building |
| `--build_type RelWithDebInfo` | Build with debug info (default: `Release`) |
| `-j <N>` | Number of parallel compile jobs (default: number of available CPUs) |
| `--fast_build` | Skip compiling some kernels to speed up compilation -- for development only |

### Building from a checkout on a network filesystem

Network filesystems (Lustre, NFS, GPFS) handle large streaming I/O well but are slow for metadata-heavy workloads. A full build creates a very large number of small files (CMake state, object files, downloaded dependencies, the build virtual environment, wheel staging), so keeping that state in the checkout makes builds on such filesystems far slower than necessary.

Pass `--build_root` (or set the `TRTLLM_BUILD_ROOT` environment variable) to keep all high-churn build state on fast local storage while the checkout stays on shared storage:

```bash
python3 scripts/build_wheel.py --build_root /tmp/trtllm-build --use_ccache -a "90" --skip_building_wheel --linking_install_binary
```

With `--build_root <dir>` set, the following default under `<dir>` instead of the checkout:

| State | Location under `<dir>` | Individual override |
|-------|------------------------|---------------------|
| CMake build directory (objects and `_deps` downloads) | `cpp-build*` | `--build_dir` |
| Build virtual environment | `venv-<python version>` | run inside an activated venv, or `--no-venv` |
| Wheel staging tree and `*.egg-info` | `wheel-staging` | `TRTLLM_WHEEL_STAGING_DIR` |
| ccache directory (with `--use_ccache`) | `ccache` | `CCACHE_DIR` |

Only final artifacts are still written into the checkout: `tensorrt_llm/libs`, `tensorrt_llm/include`, Python bindings and stubs, generated FMHA kernel sources, the configured `cpp/include/tensorrt_llm/executor/version.h`, and the `.whl` output directory (`--dist_dir`).

Related knobs for shared-storage workflows:

- `CCACHE_DIR`: point at persistent storage so compile results survive container or job restarts even when `<dir>` is ephemeral (for example, node-local `/tmp`).
- `--use-3rdparty-cache`: cache FetchContent git clones as bare repos under `TRTLLM_FETCHCONTENT_CACHE` (defaults to `3rdparty/.cache_3rdparty`), avoiding repeated full clones after a clean.

Plain local-disk builds are unaffected: without `--build_root`, all paths behave as before.

Artifact copy-back into the checkout (`tensorrt_llm/include`, the `deep_gemm`/`deep_ep`/`flash_mla` Python trees) is incremental: directory trees are populated once via a streamed tar pipeline and then kept in sync by size/mtime comparison, so a rebuild rewrites only what changed instead of re-copying ~10k files onto the (possibly network) filesystem.

#### Out-of-tree wheel builds (read-only checkout)

For CI or ephemeral-node workflows that only need a wheel, add `--out-of-tree` to guarantee the checkout is never written — it can even be mounted read-only:

```bash
python3 scripts/build_wheel.py --build_root /tmp/trtllm-build --out-of-tree --use_ccache -a "90"
```

In this mode the generated FMHA kernel sources and the configured `version.h` go to the build tree (via the `TRTLLM_FMHA_GEN_DIR` and `TRTLLM_VERSION_H_INCLUDE_DIR` CMake variables), and the wheel is assembled from a staging copy of the Python package under `<build_root>/package`, landing in `<build_root>/dist` by default. Submodules and git-lfs content must be materialized before the build (the usual `git submodule update --init --recursive`), since the build will not modify the checkout. Editable-install workflows (`--skip_building_wheel`, `--linking_install_binary`, `--install`) are incompatible with `--out-of-tree`: they import compiled artifacts from the checkout by design.

### Python-only build (no C++ compilation)

If you only need to modify Python code, you can skip C++ compilation entirely by reusing precompiled binaries:

```bash
TRTLLM_USE_PRECOMPILED=1 pip install -e .
```

This downloads a precompiled wheel matching the version in `tensorrt_llm/version.py` and extracts its compiled libraries into your working directory. Override the version with `TRTLLM_USE_PRECOMPILED=x.y.z` or specify a custom URL/path with `TRTLLM_PRECOMPILED_LOCATION`.

A precompiled install, from a wheel, a URL or a local directory (see below), replaces a directory link that a `--linking_install_binary` build made below `tensorrt_llm` (for example `tensorrt_llm/libs/ucx`) with a real directory before it writes into that directory, and replaces a file link, such as a CUDA header that build linked into `tensorrt_llm/include` or a file left by `TRTLLM_PRECOMPILED_LINK=1`, instead of writing through it; what the links pointed to is not changed. A link that the install writes no files into stays in place, except a link at `tensorrt_llm/libs` itself: it is replaced by a real directory whenever it points to a directory or the precompiled source has VisualGen libraries, because the install also removes stale VisualGen libraries from `libs`; its target is not changed. The next `--linking_install_binary` build recreates its links, and the next `TRTLLM_PRECOMPILED_LINK=1` install recreates its file links. The install stops before changing the checkout if `tensorrt_llm` or `3rdparty` is not a directory of the checkout.

A precompiled install changes the checkout in place, and two installs into one checkout must not run at the same time: run it once and let it finish before any other install or job uses the checkout. With a checkout shared by several nodes, run it on one node; then, on each other node that has its own Python environment (its own container, for example), run `pip install -e .` with neither `TRTLLM_USE_PRECOMPILED` nor `TRTLLM_PRECOMPILED_LOCATION` set.

#### Sharing one build tree between checkouts

`TRTLLM_PRECOMPILED_LOCATION` also accepts a local directory in git-clone layout, which lets a second checkout reuse a build you already have instead of downloading a wheel. By default the compiled artifacts are copied into the checkout, so each one holds its own multi-gigabyte copy. Add `TRTLLM_PRECOMPILED_LINK=1` to symlink them instead:

```bash
TRTLLM_PRECOMPILED_LINK=1 TRTLLM_PRECOMPILED_LOCATION=/path/to/built/checkout pip install -e .
```

Use this when several checkouts (for example git worktrees carrying Python-only changes) share a single built tree: nothing is duplicated, and rebuilding the shared tree updates every checkout at once. An existing `3rdparty/fmha_sm100` symlink is left in place rather than replaced, so a checkout that already shares a build tree keeps its links. The flag only applies to a local directory; it is an error to combine it with a wheel or a URL. All checkouts must stay on a commit whose C++ sources match the shared build, since the reused artifacts are not rebuilt. When the source is a local directory, the install prints a warning if the two checkouts are on different commits and any of `cpp/`, `3rdparty/`, `setup.py`, `scripts/build_wheel.py` or `requirements.txt` differ between them, naming the two commits and the first few differing files. It is only a warning, and it applies to both copy and link mode: the artifacts are equally stale either way. Like the rest of this path's output it comes from `setup.py`, which pip shows only with `pip install -v`. If an import fails afterwards with a message about rebuilding, that skew is the first thing to check.
