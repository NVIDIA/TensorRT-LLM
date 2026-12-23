<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

# Static mock interface checks

Use `test_common.interface_checks` to associate test doubles with their real
interfaces, next to the test code that defines them. Run
`scripts/run_pyrefly.sh` with product/test paths (or `--full-project`) to verify
those associations alongside normal type checking against the
**current source**. There is no central binding list or saved interface baseline.
Production files do not need decorators, imports, or other changes.

The `type-check` pre-commit hook and direct wrapper runs scan all registered
mocks for product, test, checker, and configuration inputs. The Jenkins
full-project scan also checks registered mocks. Their diagnostics bypass
diff-line and path/module filtering so changes to a production interface can
expose incompatible mocks in unchanged tests.
Results are saved under `mock_interfaces` in
`pyrefly_final_report.json`; mock diagnostics also appear in `result.errors`.
File-list checks print diagnostics, while full-project checks print only the
report path. Checks are advisory unless `--strict` is used for a file-list check;
strict checks fail on mismatches or incomplete verification. With no arguments,
the wrapper skips both checks. The standalone `scripts/check_mock_interfaces.py`
command remains available for focused mock checks.

## What the checker verifies

The checker compares registered classes and functions with their production
declarations. For instances, it checks compatibility **at the end of
initialization**. This includes explicit fixture setup, such as assigning
fields after `object.__new__` or installing a callback.
Place `verify_instance` at that point, before exercising the fixture.

The checker reads Python source with the AST and never imports or executes the
registered modules. Both helpers preserve the supplied object at runtime.
Later mutations do not affect that checkpoint's result. Use pytest assertions
to verify how calls and callbacks change the instance during the test.

The mock check compares member names and kinds, callable parameter names, order
and kinds, literal defaults, async/generator behavior, and field initialization
inferred from construction and supported setup. Field value types and callable
annotations are outside this check. Pyrefly still checks product and test
source normally through the same hook.

Registrations targeting compiled `tensorrt_llm.bindings` interfaces are skipped.
For a Python subclass, the checker records the excluded compiled base in
`skipped_checks` and still checks the Python-defined members. Instance fields
without a Python declaration may belong to that compiled base. An otherwise
clean registration that excludes a compiled interface has status `skipped`.

## Named mock classes and functions

Import the helpers at module scope, including when the decorated mock is local to
one test. Targets use a literal `"module:ClassOrFunction"` string. Import aliases
for the helper are supported.

```python
from test_common.interface_checks import mock_target

# Illustrative target: production.client:Client has this same declaration.
@mock_target("production.client:Client")
class FakeClient:
    def __init__(self, endpoint: str) -> None:
        self.endpoint = endpoint

    def send(self, text: str, *, timeout: float = 1.0) -> str:
        return "test response"

# Use the function normally with monkeypatch.setattr(), patch(..., new=...),
# or as a callback. The association belongs to its definition.
@mock_target("production.client:fetch")
def fake_fetch(key: str, *, retry: bool = False) -> bytes:
    return b"test data"
```

Class checks compare the complete statically declared interface, including
inherited members, constructors, private members, properties and class variables.
Function and method checks compare parameter names, order, kinds, literal defaults,
async/generator kind and method binding.
Positional-only parameter names can differ.
Overload declarations are compared in order. Function bodies may behave
differently; this is an interface check, not a behavioral equivalence test.

The checker uses the declared method signature, descriptors and overloads.
It recognizes Pydantic's `@computed_field` as a property.
Other method wrappers generally keep their underlying declarations.
Test assertions cover runtime behavior.

The checker treats `@contextmanager` and `@asynccontextmanager` as factories.
Their parameters must match. A bare generator, a coroutine, or a different
context manager kind produces a signature mismatch.
If only one callable has a context manager decorator, the checker cannot verify
the other callable's return value. Otherwise compatible signatures then
receive `unverified-signature`.
Put `@mock_target` above the context manager decorator.
For static and class methods, put `@staticmethod` or `@classmethod` directly
above the context manager decorator. The reverse order is unverified.

Method targets use the signature accessed through the class: ordinary methods
include their receiver, while classmethods and staticmethods expose their bound
call signatures. Preserve `classmethod` or `staticmethod` on the replacement
when the target uses that descriptor. Use
`@mock_target("production.client:Client.send", bound=True)`
for a replacement assigned directly to an instance, where Python does not insert
`self`. The checker resolves the declaring method from source; registering the
entire owning class is not required to compare an individual method.

Inline replacements can retain their original form:

```python
monkeypatch.setattr(
    client_module,
    "fetch",
    mock_target("production.client:fetch")(lambda key: b"test data"),
)
```

The marker returns the same callable. Lambda signatures, including lambdas
wrapped with `staticmethod` or `classmethod`, are checked. A dynamic `Mock` remains
unverified: neither its target nor `spec` proves that the replacement implements
the interface. Prefer a decorated named definition when one already exists.
For mocks created implicitly by `patch`, mark the patch expression:
`mock_target("production.client:fetch")(patch("production.client.fetch"))`.
The context manager or decorator is returned unchanged. Use `autospec=True`
when keeping the mock's call history. The checker verifies that the patch and
registration resolve to the same callable. For `patch.object`, pass a class and
a literal method name. An ordinary autospecced method includes `self` in its
recorded calls.

An additional optional parameter or mock-only public/private field is a mismatch,
even if ordinary structural typing would accept it. Registering a partial fake
audits its differences; it does not declare it an exact replacement or make it
pass. Missing fields remain errors. A target source file or `.pyi` must be
available to the analyzer.

## Instances that bypass initialization

When a fixture bypasses `__init__`, explicitly assign the required fields
before registering the instance.

```python
from production.client import Client
from test_common.interface_checks import verify_instance


def test_client():
    client = object.__new__(Client)
    client.endpoint = "test://endpoint"
    verify_instance(client, "production.client:Client")
    # Test operations follow the checkpoint.
```

`Client.__new__(Client)` is also recognized when the checker can establish
that the class inherits the default allocator. Allocator assignments outside
the class declaration can make that call unverified. Required fields come from
class annotations and assignments guaranteed on successful exits from the
active initializer. The checker excludes paths that end in `raise` or an
assertion with a false constant, such as `assert False`.
A supported `super().__init__()` call contributes inherited fields. If a field
is assigned inside a block with unresolved effects, such as a context manager,
omitting it can produce an `unverified` result.
Use `members` to select fields declared by assignments on some branches or in
later methods. A required field typed as `str | None` still needs a value.
An instance can use a class default unless the initializer always writes the field.
A bare annotation in the test (`client.endpoint: str`) does not initialize the field.

The checker recognizes a setter only through the `@<name>.setter` decorator.
It cannot infer where the setter stores the value. For example, if
`@rank.setter` writes to `_rank`, setting only `_rank` on a bypassed instance
gives `unverified-initialization` for `rank`.
For `rank = property(fget, fset)` or another descriptor, the checker can
report `missing-initialization` even when the backing field exists.
Assign `rank` through the descriptor during setup if the initializer does so.
A `SimpleNamespace` has no such setter and must supply `rank` directly.

The checker follows direct assignments, simple aliases, literal `setattr`, field
deletions, and `if`/`else` joins. A field written on one branch is conditional
after the join. A call with unresolved effects can make a registration
`unverified` when the checker traces a reference to the fixture through a
tracked field, container, or callback. Mutations through a conditional alias
can also make the result `unverified`.

Even during setup, the checker cannot infer every side effect. Calls to local
class methods, including `__init__` and `__call__`, and aliases formed by list
comprehensions or sequence concatenation can change the fixture without the
checker seeing the change. It can still report `matched` in those cases.
Keep setup explicit and use pytest assertions for any effects the test relies on.
The checker visits default expressions when a function or lambda is defined.
If a conditional expression can skip a `setattr` call, the checker cannot confirm the assignment.
A call such as `delattr(stub, "ready")` in a default can leave a later checkpoint
`unverified`. The same call in the function body is deferred until invocation.
Clearing `left.side_effect` on a known standard mock affects aliases of `left`.
An independently constructed mock using the same callback keeps its signature
unless the callback itself changes.
If a setter can invoke a callback, or a mock obtains its side effect through
a property or an iterator, the checker can mark captured fixtures `unverified`
during setup. It also tracks callbacks installed on just one branch.

An instance checkpoint can also be used inline, for example
`consume(verify_instance(state, "production.client:Client"))`; the checker
uses the tracked fields at that point, and the helper returns `state` unchanged.
Checkpoints inside deferred lambda bodies remain unverified because their state
at invocation cannot be inferred from the state when the lambda is created.

Use `members_only=True` for a first-layer presence and initialization check:

```python
verify_instance(previous_batch, "production.executor:BatchState", members_only=True)
```

This checks direct member names and whether required members are initialized.
It does not check member-value types, callable signatures, or nested members
inside values such as `previous_batch.sample_state`. Missing members and
unexpected members still fail; `allow_extra=True` separately permits extras.
Dataclass fields are supported with plain `@dataclass` or a literal `kw_only`
option. Fields with a `default_factory` normally need explicit initialization
when bypassing `__init__`. The checker tracks direct field assignments in the
`__post_init__` hook that the generated constructor calls.
If the hook writes a field with a class default, relying on that default
gives an `unverified` result. Set the field explicitly in the fixture.
The checker marks the hook's effects as unverified for delegation, deletions,
explicit returns, or indirect access to the receiver. The same applies if the
hook accesses a name that starts with `__`, such as `self.__class__` or
`self.__secret`.

The checker also marks initialization as unverified when it detects a replacement
of `__post_init__`. It tracks direct assignments and literal `setattr` calls in
the test module or the same test function before the checkpoint. This includes
`monkeypatch.setattr(Batch, "__post_init__", replacement)`.
It also checks module-level assignments and literal `setattr` calls in the
defining module.

The checker can miss replacements through `@patch.object`, `patch.object(...).start()`,
`mocker.patch.object`, autouse fixtures, or re-exported classes.
In these cases, the checker can still require fields from the original hook.

A namespace must supply all fields itself. Reports label this scope
`direct-members`. The default scope also checks callable signatures.

Use a literal `members` tuple when the fixture intentionally implements only
part of the target's interface:

```python
verify_instance(creator, "production.cache:KvCacheCreator", members=("_cache_transceiver_config",))
```

`selected-members` checks that each named member is declared on the production
class and available in the fixture. It allows additional fields and skips
callable signatures. A separate `mock_target` registration still checks the
registered function's signature.

When the checker cannot resolve a subclass's initializer call, a whole-instance
check can accept an inherited field without reporting it as an extra. Explicitly
selecting that field can still produce `unverified-target-member`. Comparing a
mock class with `@mock_target` can report `extra-member` for the same field.

## Namespaces and mocks

For simple data interfaces, register the constructed value:

```python
from types import SimpleNamespace
from test_common.interface_checks import verify_instance


def test_settings():
    settings = SimpleNamespace(limit=8, enabled=True)
    verify_instance(settings, "production.settings:Settings", allow_extra=True)
```

This compares the supplied fields with the target's instance interface. Namespace
objects must supply fields themselves, including fields with defaults on the real
class. `allow_extra=True` permits additional namespace fields while still checking
every required member. Omit it for an exact member-set
check. The flag must be a literal boolean so the checker can read it statically.

Python looks up implicit operations on the type. `SimpleNamespace` provides
`__repr__`, `__str__`, `__eq__`, `__ne__`, and `__dir__`.
Full checks compare their signatures. For example, `SimpleNamespace.__eq__` accepts only positional arguments.
Assigning `__len__` to a namespace instance cannot make `len(instance)` work.
The default check reports `missing-special-method` for this assignment.
`members_only=True` checks the name alone for this method.
Use a class with a `__len__` method for that operation.

For a `Mock`, supply fields directly with `Mock(ready=True)` or assign them
before the checkpoint. A literal `spec_set` list or tuple restricts field names
in the constructor, direct assignments and literal `setattr` calls.
Unpacking `Mock(**{"ready": True})` leaves initialization
unverified. Options such as `name`, `spec` and `return_value` do not initialize
instance fields. A whole-instance check still warns about dynamic mock members
even when it can check an explicitly assigned callback.
When `Mock` installs a function such as `__len__` on its dynamic class,
the checker reports `unverified-callable` because the binding can supply `self`.

### Replacing a method

The default whole-instance check compares the signature of a registered
function or lambda assigned to an instance. Use `bound=True` when the
replacement receives the caller's arguments directly, without `self`.

```python
from types import SimpleNamespace
from test_common.interface_checks import mock_target, verify_instance


@mock_target("production.runner:Runner.forward", bound=True)
def forward(inputs: list[int], *, do_preparation: bool = False) -> list[int]:
    return inputs


runner = SimpleNamespace(forward=forward)
verify_instance(runner, "production.runner:Runner")
```

A patch can change which function `types.MethodType` binds, even when the
checker can read the original declaration. The binding remains unverified.
For example, after `saved = MethodType(Real.read, real)`, calling `saved(1)`
can change `real.ready`. A later check of `ready` remains unverified even
if an `if` statement separates the binding and the call.
Use a registered function like `forward` above if the replacement needs no receiver.

To record calls, use `Mock(side_effect=forward)` or `MagicMock(side_effect=forward)`
with a registered synchronous callback, or `AsyncMock(side_effect=forward)` with
a registered async callback. Supply a name bound to the registered function in
the same scope or an inline registered lambda. Generator callbacks are unsupported.
Only `return_value` may accompany `side_effect`. Positional arguments or other
options such as `name=` leave the forwarded signature unverified.

Forwarding a call and inspecting its parameters are separate operations.
`Mock(side_effect=forward)` forwards `do_preparation` to the callback, but
`inspect.signature(mock)` still shows `(*args, **kwargs)`. Install the registered
function directly when testing code such as the autotuner that looks for
`do_preparation` in `inspect.signature(runner.forward).parameters`.

## Run and retain results

```sh
# Scan all test files for registrations. Run this after production changes too.
python3 scripts/check_mock_interfaces.py

# Focused development check; only the selected files are scanned.
python3 scripts/check_mock_interfaces.py tests/unittest/path/to/test_file.py

# Additional source/stub roots, without importing those packages.
python3 scripts/check_mock_interfaces.py --search-path /path/to/source-or-stubs \
    --report /tmp/mock-interface-report.json

```

The standalone command's default report is `mock_interface_report.json` in the working directory.
Console output identifies the registration, target and individual discrepancies.
JSON records include location, diagnostics, status, and whether the check
reported incomplete verification. `verification` is `ast-only`. A file without
registrations is not checked for mock consistency. A scan with zero registrations
reports that no interfaces were verified.

| Result | Meaning |
|---|---|
| `matched` | The declarations or tracked initialization agree with the target for the requested scope. Later instance state is outside this result. |
| `mismatched` | At least one definite difference was found. |
| `unverified` | The checker identified an uncertainty that prevents it from establishing agreement. |
| `skipped` | The checker excluded a compiled binding and found no diagnostics in the remaining interface. |

Exit status is `0` for completed checks with no differences, `1` for definite
mismatches, or `2` for analysis errors or incomplete verification. A mismatch can
also carry incomplete diagnostics; in that case the exit status is `2` and the
JSON retains both findings.

The wrapper runs the static mock scan with the installed `python3`. Discrepancies
and incomplete checks appear in the combined report, `pyrefly_final_report.json`
by default. Review
`mock_interfaces.counts` for result totals and `mock_interfaces.analysis_errors`
for analysis failures. The `mock_interfaces.check_exit_code` field records the
mock check status. Use `scripts/run_pyrefly.sh --strict` with file paths to fail
on diagnostics or incomplete checks.

## Current analysis boundaries

The checker can verify explicit functions and classes and track simple instance
setup. Unregistered mocks are outside its scope. Dynamic mocks, unresolved
bases, generated interfaces, nonliteral defaults, and helper calls that can
mutate tracked instances can leave a registration unverified.
