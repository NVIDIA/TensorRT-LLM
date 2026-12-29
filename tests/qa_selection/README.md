# QA test selection

Pick the subset of a QA test list a machine can run, before Slurm allocates it, and split
the result across GPU allocation sizes.

The cluster pipeline sends the same flat list
([`llm_function_core.txt`](../integration/test_lists/qa/functional/llm_function_core.txt)) to every
architecture. A test that cannot run on the allocated machine still occupies it and skips there,
because pytest evaluates skip conditions at run time. This plugin decides the same questions
during collection instead.

Functional tests only; perf runs are selected by their own configuration.

## Usage

```bash
cd tests/integration/defs
pytest --collect-only -q -p qa_selection.plugin --test-list=<list> --machine=B200 --selection-out-dir=out/
```

The plugin runs only when loaded with `-p qa_selection.plugin`. L0 CI never loads it; the QA
Jenkins pipelines pass it themselves.

| option | |
|---|---|
| `--machine=NAME` | the catalogue [profile](#profiles) to select for; needs no GPU. Absent: this host, recorded as `local` |
| `--nodes=N` | Number of identical nodes. Defaults to 1. Multiple nodes use a fixed allocation. |
| `--gpus-per-node=N` | Set a fixed allocation of 1 to `max_gpu_per_node` GPUs on each node. |
| `--ladder=RUNGS` | GPU allocation sizes, e.g. `1,4,8`; each test lands on the smallest rung that holds it. Overrides the profile's `ladder`, else one rung of its GPUs per node; the record's `profile` keeps the one used |
| `--selection-out-dir=DIR` | write `<machine>.json`, the record, and one `<machine>-<rung>gpu.ids` per rung. Absent: nothing is written |

The ladder chooses the question:

| question | options | writes |
|---|---|---|
| what can this machine run? | `--machine=B200 --ladder=8` | `B200.json`, `B200-8gpu.ids` |
| what can one N-GPU allocation of it run? | `--machine=B200 --ladder=N` | `B200.json`, `B200-<N>gpu.ids` |
| how does an allocation policy divide it? | `--machine=B200 --ladder=1,4,8` | `B200.json`, one list per rung |

`pytest -p qa_selection.plugin --help` documents the options. Outside `tests/integration/defs`,
also set `PYTHONPATH=tests`.

## Fixed allocations

Use one invocation for each topology. For example, select for four VR200 nodes with four GPUs each.

```bash
pytest --collect-only -q -p qa_selection.plugin --test-list=<list> \
    --machine=VR200 --nodes=4 --gpus-per-node=4 --selection-out-dir=out/vr200-4x4
```

With multiple nodes, the GPU count per node defaults to the profile maximum.
You can also use `--gpus-per-node` alone to specify a fixed allocation on one node.
Omit `--ladder` for fixed allocations. A single node without `--gpus-per-node` uses the usual ladder.

- `skip_less_device(4)` requires four GPUs on each node.
- `skip_less_mpi_world_size(16)` requires capacity for 16 ranks across all nodes.
  Selection assumes one rank per GPU. The launcher controls the actual rank count.

Four nodes with four GPUs each satisfy both requirements. Eight nodes with two GPUs each fail the first requirement.

The record keeps the original `profile` and adds `topology` with `nodes`, `gpus_per_node` and `total_gpus`.
Each test records `requirements.min_gpus_per_node` and `requirements.min_mpi_world_size`.
An absent bound is `null`. The `required_gpus` field gives the larger declared bound, or `null` when both are absent.
The single rung gives the GPU count **per node**. This example writes `VR200.json` and `VR200-4gpu.ids`.
Use a separate output directory for each topology to keep these files distinct.

## Profiles

A profile is what the selection rules ask about a machine:

```json
"B200": {
  "sm": 100,
  "device_name": "B200",
  "device_memory_mib": 183359,
  "max_gpu_per_node": 8,
  "cpu_arch": "x86_64",
  "ladder": [1, 4, 8]
}
```

`sm` is the compute capability (`10.0` is 100), `device_name` the `nvidia-smi` name without
`NVIDIA `, `device_memory_mib` its `memory.total`, and `cpu_arch` as `uname -m` prints it.
`ladder` is optional: the default `--ladder`, no rung above `max_gpu_per_node`. Add or edit one to
try another allocation policy; `--ladder` overrides it for a run.

**Named machines** are in [`core/profiles.json`](core/profiles.json). The cluster selects in a
CPU container before any GPU is allocated, so `--machine` names an entry there. To add one, run
the plugin on the machine without `--machine`, and copy the `profile` of its `local.json` under the
machine's name.

Use `--machine=L40S`, `--machine=A100` or `--machine=RTX6000SE` to select for an eight-GPU node.
Each profile uses a single rung of eight GPUs by default. The A100 profile describes the 80 GB PCIe model.
The RTX6000SE profile describes the RTX PRO 6000 Blackwell Server Edition.

Use `--machine=R100` for R100-TS2. Its driver reports `NVIDIA Graphics Device`.
The profile uses `Graphics Device` for device name checks.

**This host** needs no entry. Without `--machine`, the plugin reads the profile from `nvidia-smi`,
not counting display GPUs (`DGX Display`), and records it as `profile` in `local.json`. When
`DIR/local.json` already exists, its `profile` is used instead and nothing is probed, so a pipeline
that has measured the node saves it there first:

```json
{"profile": {"sm": 90, "device_name": "H20", "device_memory_mib": 97871, "max_gpu_per_node": 4, "cpu_arch": "x86_64"}}
```

It is the same entry, `ladder` optional. The run writes its record back to `local.json`, so a
`--ladder` given once becomes the `ladder` of later runs. A file without a valid profile is a usage
error; delete it to probe again. A host without `nvidia-smi` must name `--machine`.

## What it decides

A test is kept when the machine's card may run it and a rung holds it:

| question | answered from |
|---|---|
| may the machine's card run it? | its `skipif` reasons, looked up in `rules.json`, and its device-name and memory markers, against the profile |
| does a rung hold it, and which? | its GPU-count markers: the smallest rung at least that large, or none above the largest |

A `skipif`'s condition is never evaluated: it describes the host that collected the test. The
plugin decides the list left after `--test-list` and waive filtering, and deselects through
pytest's own hook. `<machine>.json` records the profile, the run's ladder, the counts and each test's outcome; each
`.ids` list holds one rung's node ids. The terminal shows the counts by rung and by reason, and
`-v` adds node ids. An unknown machine, a rung above the node, or a leftover list of this
machine's in the output directory is a usage error.

## Any pytest project

The plugin works for any pytest suite whose tests mark what they need. To use it in yours, see
[ADOPTING.md](ADOPTING.md).

## Layout

```text
qa_selection/
  plugin.py        the pytest hooks and options
  host.py          no --machine: this host's profile
  core/            the selection logic, plain values in
    selection.py     one run's request, and its outcome per test
    report.py        the .ids lists and the JSON record
    ladder.py        --ladder: which rung holds a test
    machine.py       --machine: may the machine's card run a test
    marks.py         what a test asks for, read from its marks
  tests/           the contract tests
  ADOPTING.md      using the plugin in another pytest project
```

## Tests

```bash
pytest tests/qa_selection/tests      # no wheel
```

The tests are the plugin's contracts with its callers: the options and files the QA pipeline's
collect step uses, the marks it reads as the integration conftest reads them, and L0 never loading
it. Most tests state a command line and the answer expected back; the SM120-family regression
checks the selection rule directly.
[`test_local_machine.py`](tests/test_local_machine.py) needs `nvidia-smi` and
[`test_unprobed_host.py`](tests/test_unprobed_host.py) a host without it; run the suite in a
`docker --gpus all` and a `docker --runtime=runc` container to cover both.

| contract | criteria |
|---|---|
| Only `-p qa_selection.plugin` loads the plugin; the integration `pytest.ini` does not | [`test_integration_ini.py`](tests/test_integration_ini.py) (1) |
| A named machine is decided from its catalogue profile, never the collecting host: its architecture, wherever the mark sits; the SM120-family rule keeps SM121 | [`test_arch.py`](tests/test_arch.py) (13) |
| Check device and MPI bounds on one or more nodes | [`test_gpu_count.py`](tests/test_gpu_count.py) (14) |
| Each kept test is on its smallest rung, in the record and in exactly one list; a test above the largest rung is deselected with its reason | [`test_ladder.py`](tests/test_ladder.py) (3), [`test_largest_rung.py`](tests/test_largest_rung.py) (1) |
| Each machine uses its default ladder and includes its profile in the record | [`test_profiles.py`](tests/test_profiles.py) (13) |
| Without `--machine`, this host is the target, recorded as `local`: a saved `local.json` profile, else a probe; a bad `local.json`, or a host it cannot probe, is a usage error before collection | [`test_saved_profile.py`](tests/test_saved_profile.py) (3), [`test_local_machine.py`](tests/test_local_machine.py) (1), [`test_unprobed_host.py`](tests/test_unprobed_host.py) (1) |

## Config

Three JSON files in `core/`. `rules.json` and `markers.json` mirror the integration suite's
`defs/conftest.py` and `defs/pytest.ini`;
[`scripts/check_qa_selection_rules.py`](../../scripts/check_qa_selection_rules.py) runs in
pre-commit and fails when they drift.

| file | holds |
|---|---|
| `profiles.json` | the cluster machines' [profiles](#profiles) |
| `rules.json` | one rule per `skipif` reason: the profile values that skip it |
| `markers.json` | each resource marker's declaration, the profile fact it bounds, and whether the conftest reads its closest mark or every level's |
