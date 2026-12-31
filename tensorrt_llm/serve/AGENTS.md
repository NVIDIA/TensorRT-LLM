<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# AGENTS.md - tensorrt_llm/serve

Scope: `tensorrt_llm/serve/` and everything under it. Supplements the repo-root `AGENTS.md`
and `tests/AGENTS.md`; `tensorrt_llm/commands/AGENTS.md` points here for the serve CLI.
Where a check enforces a rule, the rule names it; a failing check says what to change.
Name files and symbols here, never line numbers.

## Where code goes

- New endpoint: a router and a serving class under `serve/api/<dialect>/<endpoint>/`
  (`api_router.py` + `serving.py`). Create the router with `make_router()`
  (`serve/_base/routing.py`) and add a `RouterSpec` to `ROUTERS`. Never add a method or a
  route to `OpenAIServer`. Check: `tests/unittest/api_stability/test_serve_routes.py`.
- Attach a router with `app.include_router(router)` and no `prefix=`; give the prefix to
  `make_router(prefix=...)` instead. The composition root sets each serving object on
  `app.state.<bucket>_serving_<endpoint>` before attaching; routers read it from
  `request.app.state`, never from a closure.
- Anthropic Messages: `serve/api/anthropic/`. One `AnthropicMessagesServing` serves both
  servers through a `ChatBackend`; the aggregated routes are in `api_router.py`, the
  disaggregated frontend keeps its own `/v1/messages` route and calls the same class.
  Check: `tests/unittest/serve/api/anthropic/test_messages_behavior.py`.
- Model-specific behavior: a hook on `ServingExtension` (`serve/serving_extensions.py`,
  `serve/extensions/`). Do not branch on a model name in a handler.
- Prompt rendering: `serve/render/` only. Handlers do not call `apply_chat_template`.
- Request and response models: `serve/openai_protocol/<api>.py`. Import the submodule, not the
  package; the package's name table is frozen. A new field needs a row in
  `tests/unittest/api_stability/references/trtllm_serve_api.yaml`.
  Check: `tests/unittest/api_stability/test_serve_api.py` and
  `tests/unittest/serve/openai_protocol/test_openai_protocol_facade.py`.
- Register tool parsers under `serve/parsers/tool/` using
  `@register_tool_parser("<name>", model_types=(...))`. Add the module to
  `_BUILTIN_MODULES` in CLI order. The registry supplies choices and auto detection.
  See `tests/unittest/serve/parsers/tool/test_tool_parser_registry.py`.
- Register reasoning parsers under `tensorrt_llm/llmapi/reasoning/` using
  `@register_reasoning_parser("<name>", model_types=(...), resolver=...)`.
  Implement structured_output_format on the parser. Harmony uses the serving extension.
  See `tests/unittest/llmapi/reasoning/test_reasoning_parser_registry.py`.
- Routes: every server configuration's routes (path, method, route class, and the order of
  routes that can match the same request) are pinned in
  `tests/unittest/api_stability/references/trtllm_serve_routes.yaml`. A route change
  regenerates it and needs the API review committee.
  Check: `tests/unittest/api_stability/test_serve_routes.py`.
- Middleware: register built-in middleware in `serve/middleware/register.py`, which both apps
  call. Order matters (`add_middleware` inserts at the front, so the last one added is
  outermost); do not reorder. Check: `tests/unittest/serve/test_middleware_order.py`.
- Import directions between layers are tests; a PR that creates a package adds its contract.
  Check: `tests/unittest/serve/test_layering.py`.
- VisualGen serving: `serve/api/visual_gen/` is a standalone HTTP server
  (`VisualGenServer` in `server.py`, `ImageServing` and `VideoServing` on
  `VisualGenBaseServing`, routes in `api_router.py`) with no dependency on
  `OpenAIServer`, `serve/_base`, `serve/middleware`, or `serve/api/ops`. The
  VisualGen launcher in `commands/serve.py` checks the media path policy before
  loading the generator and lazily instantiates `VisualGenServer`. Only the
  VisualGen launcher, the lazy re-export in `tensorrt_llm.serve.openai_protocol`,
  and the VisualGen benchmark client reference the package. CI runs only
  VisualGen tests for changes under the package.
  Check: `tests/unittest/llmapi/apps/visual_gen/test_visual_gen_import_isolation.py` (import
  isolation in both directions and test location).
- VisualGen serve tests live under a path that contains `visual_gen/`
  (`tests/unittest/serve/api/visual_gen/`), or CI selection misses them.
- Environment variables: read them only through `serve/envs.py`, where each one is declared
  once (name, kind, default, description, secret). The published `serve/scripts/` client
  package and `serve/render/trtllm-render` bootstrap are exceptions: the bootstrap reads
  `CUDA_HOME` before it can import `tensorrt_llm`. Tests use `monkeypatch.setenv` or
  `monkeypatch.delenv`, not `setattr` on the module: a module attribute shadows its dynamic
  environment reader. Check: `tests/unittest/serve/test_envs.py`.

## Moving code

- A move PR only moves code: no reformatting, no logic change.
- A move PR is redone on the latest `main` right before merge instead of being rebased,
  and its PR body lists every moved definition with its old and new location, and every
  definition the PR changes on purpose.
- In the same PR update the multi-GPU file list (`getMultiGpuFileChanged` in
  `jenkins/L0_MergeRequest.groovy`), `.github/CODEOWNERS` and `legacy-files.txt`. A new file
  takes the formatting group of the file its code comes from.
- Old import paths: a move deletes the old module (or the moved names) without a shim and
  rewrites every import of it in the repository, tests included; module paths written as
  strings (patch targets, subprocess command lines, `_LAZY_ATTRS` in `serve/__init__.py`) are
  fixed by hand. The PR body lists "old path → new path" for the release notes. Only five old
  paths keep a shim, because code outside the repository imports them:
  `tensorrt_llm/llmapi/reasoning_parser.py`, `serve/tool_parser/`,
  `serve/openai_disagg_server.py`, `serve/openai_server.py` and `commands/serve.py`. A shim
  re-exports public names only, lists them in `__all__` (or `_LAZY_NAMES` in
  `commands/serve.py`), warns once with `FutureWarning`, and has its rows in
  `tests/unittest/serve/test_shim_identity.py`.
- `OpenAIDisaggServer` (`serve/openai_disagg_server.py`) is subclassed outside the repository
  (NeMo-RL). Keep its constructor `(config, req_timeout_secs=..., coordinator_url=None)`,
  `self.app` with every route registered when `__init__` returns,
  `__call__(host, port, sockets=None)`, `_wrap_entry_point`, `_handle_exception` and
  `_perf_metrics_collector.http_exceptions`, or agree the change with the NeMo-RL owners
  first. Check: `tests/unittest/disaggregated/test_disagg_server_contract.py`.
- `mock.patch("old.module.name")` does not follow moved code. Grep the tests for every moved
  name, including `monkeypatch.setattr(module, "name", ...)` and dotted paths split across lines.

## Tests

- Register every new test file in a CI list in the same PR (`tests/AGENTS.md`). Serve tests
  that need no GPU go in `tests/integration/test_lists/test-db/l0_cpu.yml` and must contain
  `pytest.mark.cpu_only`, or the CPU stage collects nothing from them.
- New serve tests mirror the package: `tests/unittest/serve/` for `tensorrt_llm/serve/`.
- Build servers with the factory and fake generators in `tests/test_common/serve/`
  (`isolated_serve_env`), never `object.__new__(OpenAIServer)` or
  `object.__new__(OpenAIDisaggServer)`. Check: `tests/unittest/serve/test_no_object_new.py`.
- List an app's routes with `effective_routes()` from `tests/test_common/serve/routes.py`, not
  `app.routes`: FastAPI 0.139 keeps included routers as objects without `.path`.
- The harmony tests guard whole files with try-imports. After renaming anything they import,
  run them with `pytest -rs` and check that nothing is skipped as "not importable": a green run
  can mean every test was skipped.

## Checklists

- Test parser streaming across chunk boundaries, multiple calls and truncated streams.
- Endpoint: package under `serve/api/`; `RouterSpec` in `ROUTERS`; regenerate the route
  snapshot (API review); multi-GPU list entry if it runs on the disaggregated path; CPU test
  registered in `tests/integration/test_lists/test-db/l0_cpu.yml`.

## Commands

- All serve CPU tests (the runner exits when `LLM_MODELS_ROOT` is unset):
  `LLM_MODELS_ROOT=/path/to/models PYTHONPATH=tests python3 -m test_common.serve.cpu_tests`
- Route snapshot: `pytest -m cpu_only tests/unittest/api_stability/test_serve_routes.py tests/unittest/serve/api/visual_gen/test_routes_visual_gen.py`
- Regenerate the route snapshot: `PYTHONPATH=tests python3 -m test_common.serve.routes --write`
- API gates: `pytest tests/unittest/api_stability/test_serve_api.py tests/unittest/api_stability/test_serve_cli.py`
- Extensions and parsers: `pytest tests/unittest/llmapi/apps/test_serving_extensions.py tests/unittest/llmapi/apps/test_tool_parsers.py`
- Disaggregated router and coordinator (CPU): `pytest tests/unittest/disaggregated -m cpu_only -q`
- Which CI stage runs a test: `python scripts/test_to_stage_mapping.py --tests "<test>"`. It
  matches the text of list entries and does not expand directories: a file listed through its
  directory maps only when you pass the directory entry, e.g. `--tests "unittest/serve"` for
  anything under `tests/unittest/serve/`.
- Tests that load model files need `LLM_MODELS_ROOT` (the harmony tests' autouse fixture does).
