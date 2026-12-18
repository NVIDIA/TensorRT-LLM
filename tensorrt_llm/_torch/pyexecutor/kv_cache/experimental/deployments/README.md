# Deployments: atrium's settings per key

A key, `engine/model/system/ctx/gen/workload` (for example `trtllm/muse-spark-nvfp4/gb300-nvl72/dwdp8/dep16/<workload>`),
resolves to one profile: the values of atrium's own settings, each with the file:line it came from. A key selects no
code and holds no engine configuration:

- **atrium's settings** live here: `policy.*` and `path.*` (the service's `--set`), `service.*` (its flags), and
  `<role>.rank.*` (atrium's variables of a role's worker processes);
- **the engine's configuration** (its arguments, its environment, its parallel shape) is its launch recipe's, never a
  file here. Atrium checks the part it relies on when a rank starts;
- **facts the engine or the node reports** (layer groups, window, block size, KV capacity, binding, launch-ahead, NIC
  rails, the NVLink fabric domain) come from the ranks' hello and platform discovery. A `[facts]` table here holds only
  what nothing reports (measured link rates, for example), as the evidence behind a setting of the same file; no
  process reads it.

A dimension may be part of the key only if it is known before the deployment starts, constant for its life, and it
changes which code runs or a measured input of its profile (the hardware, the layout's structure, the workload's
statistics). Tuning knobs are values of a profile, never dimensions (`atrium/profiles/key.py`).

The files:

- `facets/<dimension>/<value>.toml`: one per dimension value. It sets only the names its dimension owns
  (`atrium/profiles/names.py`, `OWNERS`). A layout family's facet (`facets/ctx/dwdp.toml`) applies before a size's
  (`dwdp8`), or alone when the size has no facet of its own.
- `rules/<name>.toml`: `match = "<pattern>"` over two dimensions or more (`*`, `dwdp*`): what a combination of them
  needs. A more specific rule wins; two equally specific rules may not disagree.
- `keys/<key>/profile.toml`: status (`maintained` keys have a baseline), an optional `inherits`, its own values.

This folder ships the facets and the rule that hold no workload's values: the engine (`trtllm`), the model
(`muse-spark-nvfp4`), the system (`gb300-nvl72`), the context layouts (`dep4`, the `dwdp` family), the generation
layout (`dep16`) and the rule for TensorRT-LLM's DWDP context servers on GB300. It ships no workload facet and no key:
a workload's priors (`core/config.py` `PRIORS`, the in-flight dedupe values) are a deployment's own. A deployment that
runs a key keeps a deployments folder of its own (these files, its workload's facet, its keys) and names it by
`ATRIUM_DEPLOYMENTS`; TensorRT-LLM's tests do so with a test workload of hand-set values.

One loader reads them (`atrium/profiles/load.py`), for the process that asks: the service (`--profile KEY`, or one
facet alone, `--profile system=gb300-nvl72`). A profile's values apply first; the command line wins, and every value
is printed with its source. Without a profile nothing reads these files.

The loader reads this folder beside the package, or the one `ATRIUM_DEPLOYMENTS` names instead. A folder that does not
exist is an error naming that variable; a key whose workload facet or key file is missing does not resolve, and a
feature that needs a workload's priors refuses to start without them (`core/config.py` `require_priors`).

```bash
trtllm-atrium profiles validate
trtllm-atrium profiles env system=gb300-nvl72 --role gen
ATRIUM_DEPLOYMENTS=/path/to/deployments trtllm-atrium profiles explain KEY
ATRIUM_DEPLOYMENTS=/path/to/deployments trtllm-atrium service --expect 36 --profile KEY ...
```

## Rank settings

A role's `<role>.rank.*` values are the environment of its worker processes, which no atrium process sets: the
launcher does, from the profile, and the service checks what the ranks had.

- **The launcher applies them.** `trtllm-atrium profiles env SPEC --role ctx|gen` (SPEC: a key, or one facet,
  `system=gb300-nvl72`) prints one line per value, `export NAME="${NAME:-value}"  # <file>:<line>`, in the form the
  rank parses (a list as `48,46`, true / false as `1` / `0`). A launcher evaluates them in the shell that starts that
  role's workers, after its own environment: `eval "$(trtllm-atrium profiles env KEY --role ctx)"`, or `source` of a
  file it wrote with them. A variable the recipe already sets (to anything but the empty text) keeps the recipe's
  value; the profile fills what the recipe leaves unset.
- **The service checks them.** Every TensorRT-LLM rank's hello reports the atrium variables in effect in its process,
  each with its value and whether the environment or the code's default gave it (`adapters/trtllm/envreport.py`). A
  service started with `--profile` compares every rank of a role with the profile's `<role>.rank.*` values and logs
  each difference once per role and variable when the directory is built: the variable, the profile's value and
  file:line, the ranks' values and sources and how many ranks have each. Its stats carry them (`rank_settings`). It
  applies nothing and changes no message: a difference is reported, never acted on. Without `--profile` nothing is
  compared.

Two values agree when they hold the same items, comma-separated, as text or as numbers (`45,43` and `45, 43.0`). A
default is the code's literal, read from the package's manifest (`atrium/manifest.json`, `env_reads`); where the code
computes a value at start-up instead (a context rank's chunk and claim reserve, from the engine's `max_num_tokens`) the
literal is the fallback, and the rank's start-up log names the value it took.
