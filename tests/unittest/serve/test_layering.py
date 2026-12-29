# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Import directions between serving layers, written as tests.

Each pull request that creates a package under ``tensorrt_llm/serve`` adds its
contract here. A contract forbids imports by module prefix; a baseline allowance
records the imports that existed when the contract was written and only shrinks.
"""

import ast
import textwrap
from pathlib import Path

import pytest
from test_common.serve.layering import (
    Contract,
    ImportEdge,
    build_import_graph,
    check_contracts,
    stale_allowances,
)

pytestmark = pytest.mark.cpu_only

REPO_ROOT = Path(__file__).resolve().parents[3]

CONTRACTS = (
    Contract(
        name="reasoning parsers are shared by LLM and serving",
        importers=("tensorrt_llm.llmapi.reasoning", "tensorrt_llm.llmapi._name_registry"),
        forbidden=("tensorrt_llm.serve", "tensorrt_llm.commands"),
        fix="Keep reasoning parsers independent of serving.",
    ),
    Contract(
        name="protocol conversion receives the selected constraint builder",
        importers=("tensorrt_llm.serve.openai_protocol",),
        forbidden=("tensorrt_llm.llmapi.reasoning", "tensorrt_llm.serve.serving_extensions"),
        fix="Resolve structured output in the serving layer.",
    ),
    Contract(
        name="tool parsers do not depend on request handlers",
        importers=("tensorrt_llm.serve.parsers",),
        forbidden=(
            "tensorrt_llm.serve.openai_server",
            "tensorrt_llm.serve.postprocess_handlers",
            "tensorrt_llm.serve.responses_utils",
        ),
        fix="Keep request handling outside the parser package.",
    ),
    Contract(
        name="render core has no HTTP or executor dependency",
        importers=(
            "tensorrt_llm.serve.render.chat",
            "tensorrt_llm.serve.render.decisions",
            "tensorrt_llm.serve.render.pplx_decision",
            "tensorrt_llm.serve.render.resources",
            "tensorrt_llm.serve.render.fingerprint",
            "tensorrt_llm.serve.render.prompt_types",
            "tensorrt_llm.serve.render.prompt_embeds",
        ),
        forbidden=(
            "fastapi",
            "starlette",
            "tensorrt_llm.executor",
            "tensorrt_llm.llmapi.engine_client",
        ),
        fix=(
            "Keep HTTP code in serve/render/api_router.py or _http.py and pass engine data "
            "in through RenderResources."
        ),
    ),
    Contract(
        name="decision protocol models do not import HTTP handlers",
        importers=("tensorrt_llm.serve.decision.openai", "tensorrt_llm.serve.decision.systemone"),
        forbidden=(
            "fastapi",
            "starlette",
            "tensorrt_llm.serve.decision.routes",
            "tensorrt_llm.serve.openai_server",
        ),
        fix="Keep HTTP handlers in serve/decision/routes.py.",
    ),
    Contract(
        name="gRPC frontends do not reach into serve",
        importers=("tensorrt_llm.grpc",),
        forbidden=("tensorrt_llm.serve",),
        allowed=frozenset(
            {
                (
                    "tensorrt_llm.grpc.openengine.server",
                    "tensorrt_llm.serve._frontend_processes",
                    name,
                )
                for name in (
                    "FrontendStartupCancelled",
                    "_init_multi_frontend_mode",
                    "_signal_frontend_ready",
                    "_spawn_attached_frontends",
                    "_terminate_attached_frontends",
                )
            }
            | {
                (
                    "tensorrt_llm.grpc.openengine.server",
                    "tensorrt_llm.serve._perf_metrics_config",
                    "resolve_perf_metrics_config",
                )
            }
        ),
        fix=(
            "gRPC frontends use serving code only through public entry points; add a public "
            "API in tensorrt_llm/llmapi instead. The baseline only shrinks: delete an "
            "allowance when its import goes away."
        ),
    ),
    Contract(
        name="serve/middleware/ depends on no server, endpoint or Responses module",
        importers=("tensorrt_llm.serve.middleware",),
        forbidden=(
            "tensorrt_llm.serve.api",
            "tensorrt_llm.serve.openai_server",
            "tensorrt_llm.serve.openai_disagg_server",
            "tensorrt_llm.serve.responses_utils",
        ),
        fix=(
            "Middleware is shared by both apps: pass what it needs into register_middlewares "
            "from the composition root instead of importing a server or an endpoint package."
        ),
    ),
    Contract(
        name="serve/_base/ does not import serve/api/",
        importers=("tensorrt_llm.serve._base",),
        forbidden=("tensorrt_llm.serve.api",),
        fix=(
            "serve/_base/ is shared infrastructure and must not depend on endpoint "
            "packages; pass what it needs in from the composition root."
        ),
    ),
    Contract(
        name="the Anthropic package does not import a server",
        importers=("tensorrt_llm.serve.api.anthropic",),
        forbidden=(
            "tensorrt_llm.serve.openai_server",
            "tensorrt_llm.serve.openai_disagg_server",
        ),
        fix=(
            "serve/api/anthropic/ serves both servers; take the chat backend and other "
            "dependencies through constructors and never import a server module."
        ),
    ),
    Contract(
        name="serve/api/ and serve/_base/ do not import the composition root",
        importers=("tensorrt_llm.serve.api", "tensorrt_llm.serve._base"),
        forbidden=("tensorrt_llm.serve.openai_server", "tensorrt_llm.serve.app"),
        fix=(
            "Endpoint packages and serve/_base/ must not import the composition root "
            "(serve/openai_server.py or serve/app.py); the root imports them and injects "
            "what they need. Move the shared helper to serve/_base/ instead."
        ),
    ),
    Contract(
        name="openai_protocol imports no handler module",
        importers=("tensorrt_llm.serve.openai_protocol",),
        forbidden=(
            "tensorrt_llm.serve.openai_server",
            "tensorrt_llm.serve.openai_disagg_server",
            "tensorrt_llm.serve.openai_disagg_service",
            "tensorrt_llm.serve.openai_service",
            "tensorrt_llm.serve.coordinator_server",
            "tensorrt_llm.serve.openai_video_routes",
            "tensorrt_llm.serve.responses_utils",
            "tensorrt_llm.serve.postprocess_handlers",
            "tensorrt_llm.serve.harmony_adapter",
            "tensorrt_llm.serve.anthropic_adapter",
            "tensorrt_llm.serve.anthropic_batches",
            "tensorrt_llm.serve.api",
            "tensorrt_llm.serve.app",
            "tensorrt_llm.serve.disagg",
        ),
        include_type_checking=True,
        fix=(
            "serve/openai_protocol/ holds request and response models and the helpers that turn "
            "them into engine parameters; servers, handlers and routers import it, never the "
            "reverse. Move the code that needs the handler module out of the "
            "protocol package, or have the caller pass the value in."
        ),
    ),
    Contract(
        name="worker cancellation routes do not depend on frontend placement or coordination",
        importers=("tensorrt_llm.serve.api.ops.context_cancellation",),
        forbidden=(
            "tensorrt_llm.serve.disagg_coordinator",
            "tensorrt_llm.serve.openai_disagg_service",
            "tensorrt_llm.serve.router",
        ),
        fix="Dispatch cancellation to the worker executor injected by the composition root.",
    ),
    Contract(
        name="serve/_base depends on no server or endpoint module",
        importers=("tensorrt_llm.serve._base",),
        forbidden=(
            "tensorrt_llm.serve.api",
            "tensorrt_llm.serve.app",
            "tensorrt_llm.serve.coordinator_server",
            "tensorrt_llm.serve.openai_disagg_server",
            "tensorrt_llm.serve.openai_disagg_service",
            "tensorrt_llm.serve.openai_server",
            "tensorrt_llm.serve.openai_service",
            "tensorrt_llm.serve.perf_metrics",
        ),
        fix=(
            "serve/_base is shared infrastructure: endpoint modules import it, never the reverse."
        ),
    ),
    Contract(
        name="disaggregated modules do not import the Responses implementation",
        importers=(
            "tensorrt_llm.serve.openai_client",
            "tensorrt_llm.serve.openai_service",
            "tensorrt_llm.serve.openai_disagg_server",
            "tensorrt_llm.serve.openai_disagg_service",
            "tensorrt_llm.serve.disagg_coordinator",
            "tensorrt_llm.serve.output_length_predictor",
            "tensorrt_llm.serve.router",
        ),
        forbidden=("tensorrt_llm.serve.responses_utils",),
        fix=(
            "Import ResponseHooks, done_generator and UCompletionResponseOrGenerator from "
            "tensorrt_llm.serve._base.service_types, PeriodicLatencyLogger from "
            "tensorrt_llm.serve._base.latency_logger and get_steady_clock_now_in_seconds from "
            "tensorrt_llm._utils. Responses stream code shared with the disaggregated frontend "
            "belongs in tensorrt_llm/serve/_base/responses_stream.py."
        ),
    ),
    Contract(
        name="the shared Responses stream module is a leaf below both servers",
        importers=("tensorrt_llm.serve._base.responses_stream",),
        forbidden=(
            "tensorrt_llm.serve.openai_server",
            "tensorrt_llm.serve.app",
            "tensorrt_llm.serve.responses_utils",
            "tensorrt_llm.serve.openai_disagg_server",
            "tensorrt_llm.serve.openai_disagg_service",
            "tensorrt_llm.serve.openai_client",
            "tensorrt_llm.serve.openai_service",
            "tensorrt_llm.serve.disagg_coordinator",
            "tensorrt_llm.serve.output_length_predictor",
            "tensorrt_llm.serve.router",
            "tensorrt_llm.executor",
        ),
        # The stream guard classifies the executor's stream-ending exception types.
        allowed=frozenset(
            {
                ("tensorrt_llm.serve._base.responses_stream", "tensorrt_llm.executor.utils", name)
                for name in (
                    "EngineDeadError",
                    "RequestError",
                )
            }
        ),
        fix=(
            "tensorrt_llm/serve/_base/responses_stream.py holds the Responses stream lifecycle "
            "both servers use (terminal events, termination codes, guard, keepalive, "
            "renumbering). It imports the protocol models, other serve/_base/ modules and, from the "
            "executor, only its error contract in tensorrt_llm.executor.utils. Code that needs the "
            "Responses implementation or more of the executor stays in responses_utils.py; pass a "
            "callable in instead of importing it here."
        ),
    ),
    Contract(
        name="llmapi/engine_client/grpc/ is a pure protocol client with no serve or commands imports",
        importers=("tensorrt_llm.llmapi.engine_client.grpc",),
        forbidden=(
            "tensorrt_llm.serve",
            "tensorrt_llm.commands",
            "tensorrt_llm._torch",
            "tensorrt_llm.grpc",
            "tensorrt_llm.executor.grpc",
        ),
        fix=(
            "Keep tensorrt_llm.llmapi.engine_client.grpc free of serving, CLI, runtime, and "
            "engine-server imports; expose duck-typed metadata on engine exceptions/proxy instead."
        ),
    ),
    Contract(
        name="llmapi/engine_client/grpc_proxy talks to trtllm.engine.v1 without serve, commands, or runtime imports",
        importers=("tensorrt_llm.llmapi.engine_client.grpc_proxy",),
        forbidden=(
            "tensorrt_llm.serve",
            "tensorrt_llm.commands",
            "tensorrt_llm._torch",
            "tensorrt_llm.grpc",
            "tensorrt_llm.executor.grpc",
        ),
        fix=(
            "Keep tensorrt_llm.llmapi.engine_client.grpc_proxy free of serving, CLI, local "
            "runtime, and engine-server imports; reuse tensorrt_llm.llmapi.engine_client.grpc "
            "and tensorrt_llm.executor contracts instead."
        ),
    ),
    Contract(
        name="serve/exception_handling/ imports no server, VisualGen or Responses module",
        importers=("tensorrt_llm.serve.exception_handling",),
        forbidden=(
            "tensorrt_llm.serve.openai_server",
            "tensorrt_llm.serve.openai_disagg_server",
            "tensorrt_llm.serve.app",
            "tensorrt_llm.serve.api.visual_gen",
            "tensorrt_llm.serve._visual_gen_errors",
            "tensorrt_llm.serve.openai_video_routes",
            "tensorrt_llm.serve.responses_utils",
        ),
        fix=(
            "The error registry is shared by both apps and every role: the composition root "
            "injects what it needs, and VisualGen code registers the VisualGen renderer on "
            "app.state.error_renderers from its own route registration, which only the "
            "VisualGen role runs."
        ),
    ),
    Contract(
        name="serve/exception_handling/ and serve/_base/errors.py import no VisualGen module",
        importers=("tensorrt_llm.serve.exception_handling", "tensorrt_llm.serve._base.errors"),
        forbidden=(
            "tensorrt_llm.serve.api.visual_gen",
            "tensorrt_llm.serve._visual_gen_errors",
            "tensorrt_llm.serve.openai_video_routes",
        ),
        include_type_checking=True,
        fix=(
            "The error registry and serve/_base/errors.py serve every role, and only the "
            "VisualGen role may load VisualGen code, not even for type checking: VisualGen "
            "code registers its renderer from its own route registration."
        ),
    ),
)


@pytest.fixture(scope="module")
def edges():
    return build_import_graph(REPO_ROOT / "tensorrt_llm", "tensorrt_llm")


def test_contracts_hold(edges):
    assert check_contracts(edges, CONTRACTS) == []


def test_no_stale_allowances(edges):
    assert stale_allowances(edges, CONTRACTS) == []


_API_PREFIX = "tensorrt_llm.serve.api"


def _api_package_of(module: str):
    """The endpoint package of a module under ``tensorrt_llm.serve.api``.

    The package is the first two components below ``api`` for ``openai`` and
    ``ops`` (``openai.chat``, ``ops.system``) and the first one otherwise
    (``anthropic``, ``visual_gen``).
    """
    below = module.split(".")[3:]
    if below and below[0] in ("openai", "ops"):
        return tuple(below[:2])
    return tuple(below[:1])


def _under_api(module: str) -> bool:
    return module == _API_PREFIX or module.startswith(_API_PREFIX + ".")


def _cross_package_imports(edges) -> list:
    """Imports between endpoint packages, matched per imported name as check_contracts does.

    ``from tensorrt_llm.serve import api`` names the api root package and
    ``from tensorrt_llm.serve.api.ops import system`` names ``ops.system``: the
    package is read off ``<module>.<name>``, not off the ``from`` module alone.
    """
    problems = []
    for edge in edges:
        if edge.type_checking or not _under_api(edge.importer):
            continue
        for name in edge.names or ("",):
            target = f"{edge.imported}.{name}" if name else edge.imported
            if not _under_api(target):
                continue
            if _api_package_of(target) != _api_package_of(edge.importer):
                problems.append(
                    f"serve/api/ packages do not import each other: {edge.importer} "
                    f"(line {edge.lineno}) imports `{target}`. Share code through serve/_base/ "
                    "or inject it from the composition root."
                )
    return problems


def test_api_packages_do_not_import_each_other(edges):
    assert _cross_package_imports(edges) == []


def test_cross_package_classification_reads_the_imported_name():
    def edge(importer, imported, names):
        return ImportEdge(
            importer=importer,
            imported=imported,
            names=names,
            lineno=1,
            in_function=False,
            type_checking=False,
        )

    system = "tensorrt_llm.serve.api.ops.system.api_router"
    # Parent-package forms resolve to the submodule they name: the same package.
    assert _cross_package_imports([edge(system, "tensorrt_llm.serve.api.ops", ("system",))]) == []
    assert (
        _cross_package_imports([edge(system, "tensorrt_llm.serve.api.ops.system", ("serving",))])
        == []
    )
    # The api root, a sibling package and another dialect are cross-package, whatever the form.
    assert len(_cross_package_imports([edge(system, "tensorrt_llm.serve", ("api",))])) == 1
    assert (
        len(_cross_package_imports([edge(system, "tensorrt_llm.serve.api.ops", ("metrics",))])) == 1
    )
    anthropic = "tensorrt_llm.serve.api.anthropic.serving"
    assert len(_cross_package_imports([edge(system, anthropic, ("AnthropicServing",))])) == 1
    # Importers outside serve/api/ are not classified here.
    root = "tensorrt_llm.serve.openai_server"
    assert (
        _cross_package_imports(
            [edge(root, "tensorrt_llm.serve.api.ops.system.serving", ("SystemServing",))]
        )
        == []
    )


def test_api_init_imports_nothing():
    tree = ast.parse((REPO_ROOT / "tensorrt_llm" / "serve" / "api" / "__init__.py").read_text())
    imports = [node for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom))]
    assert imports == [], (
        "serve/api/__init__.py imports nothing: attach_routers imports routers by role; an "
        "import here would load them for every role and break the VisualGen CI selection."
    )


# ---------------------------------------------------------------------------
# Self-test on a synthetic package: the graph must see every import form.
# ---------------------------------------------------------------------------


@pytest.fixture
def synthetic_package(tmp_path):
    pkg = tmp_path / "layerpkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "inner.py").write_text("VALUE = 1\n")
    (pkg / "top.py").write_text(
        textwrap.dedent(
            """
            from typing import TYPE_CHECKING

            import os
            from json import dumps, loads

            from .inner import VALUE

            if TYPE_CHECKING:
                import socket

            def late():
                import importlib

                importlib.import_module("collections.abc")
                from ..sibling import thing  # noqa: F401
                return VALUE
            """
        )
    )
    return pkg


def test_import_graph_records_every_form(synthetic_package):
    edges = build_import_graph(synthetic_package, "layerpkg")
    by_imported = {edge.imported: edge for edge in edges}

    assert by_imported["os"].names == ()
    assert not by_imported["os"].in_function and not by_imported["os"].type_checking
    assert by_imported["json"].names == ("dumps", "loads")
    assert by_imported["layerpkg.inner"].names == ("VALUE",)  # relative import resolved
    assert by_imported["socket"].type_checking
    assert by_imported["importlib"].in_function
    assert by_imported["collections.abc"].names == ()  # importlib.import_module literal
    assert by_imported["collections.abc"].in_function
    assert by_imported["sibling"].names == ("thing",)  # level-2 relative from layerpkg.top


def test_contract_violation_and_allowance(synthetic_package):
    edges = build_import_graph(synthetic_package, "layerpkg")
    contract = Contract(
        name="top does not import json",
        importers=("layerpkg.top",),
        forbidden=("json",),
        fix="Use the serializer helper instead.",
    )
    problems = check_contracts(edges, [contract])
    assert len(problems) == 2  # one per from-import name
    assert "contract 'top does not import json'" in problems[0]
    assert "Use the serializer helper instead." in problems[0]

    allowed = Contract(
        name="top does not import json",
        importers=("layerpkg.top",),
        forbidden=("json",),
        allowed=frozenset({("layerpkg.top", "json", "dumps"), ("layerpkg.top", "json", "loads")}),
        fix="Use the serializer helper instead.",
    )
    assert check_contracts(edges, [allowed]) == []
    assert stale_allowances(edges, [allowed]) == []

    stale = Contract(
        name="top does not import json",
        importers=("layerpkg.top",),
        forbidden=("json",),
        allowed=frozenset({("layerpkg.top", "json", "gone")}),
        fix="Use the serializer helper instead.",
    )
    messages = stale_allowances(edges, [stale])
    assert len(messages) == 1 and "the baseline only shrinks" in messages[0]


def test_parent_package_import_of_a_forbidden_module(synthetic_package):
    # Both forms record the edge against the parent package, with the forbidden
    # submodule only as an imported name.
    (synthetic_package / "via_parent.py").write_text(
        textwrap.dedent(
            """
            from layerpkg import inner, top
            from . import inner as relative_inner
            """
        )
    )
    edges = build_import_graph(synthetic_package, "layerpkg")
    contract = Contract(
        name="no inner",
        importers=("layerpkg.via_parent",),
        forbidden=("layerpkg.inner",),
        fix="Import VALUE through layerpkg.top.",
    )
    problems = check_contracts(edges, [contract])
    assert len(problems) == 2  # `top` from the same statement is not flagged
    assert "(line 2) imports `layerpkg.inner`." in problems[0]  # from layerpkg import inner
    assert "(line 3) imports `layerpkg.inner`." in problems[1]  # from . import inner

    allowed = Contract(
        name="no inner",
        importers=("layerpkg.via_parent",),
        forbidden=("layerpkg.inner",),
        allowed=frozenset({("layerpkg.via_parent", "layerpkg", "inner")}),
        fix="Import VALUE through layerpkg.top.",
    )
    assert check_contracts(edges, [allowed]) == []
    assert stale_allowances(edges, [allowed]) == []


def test_type_checking_imports_are_skipped_by_default(synthetic_package):
    edges = build_import_graph(synthetic_package, "layerpkg")
    contract = Contract(
        name="no socket",
        importers=("layerpkg",),
        forbidden=("socket",),
        fix="unused",
    )
    assert check_contracts(edges, [contract]) == []
    including = Contract(
        name="no socket",
        importers=("layerpkg",),
        forbidden=("socket",),
        include_type_checking=True,
        fix="unused",
    )
    assert len(check_contracts(edges, [including])) == 1


def test_serve_base_contract_rejects_server_and_endpoint_imports(tmp_path):
    base_dir = tmp_path / "serve" / "_base"
    base_dir.mkdir(parents=True)
    (base_dir / "__init__.py").write_text("")
    (base_dir / "bad.py").write_text(
        textwrap.dedent(
            """
            import tensorrt_llm.serve.coordinator_server
            import tensorrt_llm.serve.api.ops.system.serving
            import tensorrt_llm.serve.perf_metrics
            """
        )
    )
    edges = build_import_graph(tmp_path, "tensorrt_llm")
    problems = check_contracts(edges, CONTRACTS)
    base_problems = [
        problem
        for problem in problems
        if "serve/_base depends on no server or endpoint module" in problem
    ]
    assert len(base_problems) == 3
