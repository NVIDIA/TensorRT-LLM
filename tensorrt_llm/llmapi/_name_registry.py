# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared registration and checkpoint selection for parsers and serving extensions."""

import sys
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from importlib import import_module
from threading import RLock
from types import ModuleType
from typing import Generic, TypeVar

from tensorrt_llm.logger import logger

T = TypeVar("T")


@dataclass(frozen=True)
class ParserSelection:
    """A resolver can attach additional information to its selection."""

    parser: str | None


Resolver = Callable[[str], str | ParserSelection | None]


class NameRegistry(Generic[T]):
    """Load built-ins on demand and give external registrations precedence."""

    def __init__(self, kind: str, *, builtin_package: str, builtin_modules: Sequence[str]) -> None:
        self.kind = kind
        self.builtin_package = builtin_package
        self.builtin_modules = tuple(builtin_modules)
        self.table: dict[str, T] = {}
        self.model_type_names: dict[str, str] = {}
        self._origins: dict[str, str] = {}
        self._model_origins: dict[str, str] = {}
        self._resolvers: dict[str, Resolver] = {}
        self._load_lock = RLock()
        self._loaded = self._loading = False

    def _builtin(self, origin: str) -> bool:
        return origin == self.builtin_package or origin.startswith(self.builtin_package + ".")

    def _accept(self, key: str, old: str | None, new: str, *, model: bool = False) -> bool:
        if old is None or old == new:
            return True
        kind = "model type" if model else self.kind
        if self._builtin(old) and self._builtin(new):
            if model:
                raise ValueError(
                    f"model type {key!r} is claimed by both {old} and {new}. "
                    "Keep it on one decorator and use resolver= to choose between parsers."
                )
            raise ValueError(
                f"{kind} {key!r} is registered twice in tensorrt_llm: {old} and {new}. "
                "Built-in names must be unique."
            )
        if self._builtin(old) or self._builtin(new):
            builtin, external = (old, new) if self._builtin(old) else (new, old)
            logger.warning(
                f"{kind} {key!r}: out-of-tree {external} is used instead of built-in {builtin}"
            )
            return external == new
        logger.warning(f"{kind} {key!r}: {new} replaces {old}")
        return True

    def register(
        self,
        name: str,
        obj: T,
        *,
        origin: str,
        model_types: Iterable[str] = (),
        resolver: Resolver | None = None,
    ) -> None:
        """Check all claims before changing either live table.

        Model types select names independently of the implementation registered
        under that name. Replacing a parser therefore retains its auto aliases.
        """
        replace = self._accept(name, self._origins.get(name), origin)
        claims = [
            key
            for key in model_types
            if self._accept(key, self._model_origins.get(key), origin, model=True)
        ]
        if replace:
            self.table[name] = obj
            self._origins[name] = origin
        for key in claims:
            self.model_type_names[key] = name
            self._model_origins[key] = origin
            if resolver is None:
                self._resolvers.pop(key, None)
            else:
                self._resolvers[key] = resolver

    def load_builtins(self) -> None:
        if self._loaded:
            return
        # Other threads must wait for all decorators, even when a built-in
        # queries the registry recursively during its own import.
        with self._load_lock:
            if self._loaded or self._loading:
                return
            self._loading = True
            try:
                preloaded = any(self._builtin(origin) for origin in self._origins.values())
                for module in self.builtin_modules:
                    import_module(module)
                if preloaded:
                    # Direct imports (e.g. Inkling's shared grammar) can run a
                    # decorator before discovery. Keep CLI order independent
                    # of which parser a caller imported first.
                    order = {module: i for i, module in enumerate(self.builtin_modules)}

                    def position(name: str) -> int:
                        origin = self._origins.get(name, "")
                        matched = [
                            mod
                            for mod in self.builtin_modules
                            if origin == mod or origin.startswith(mod + ".")
                        ]
                        if not matched:
                            return len(order)
                        return order[max(matched, key=len)]

                    for name in sorted(self.table, key=position):
                        self.table[name] = self.table.pop(name)
                self._loaded = True
            finally:
                self._loading = False

    def get(self, name: str) -> T | None:
        self.load_builtins()
        return self.table.get(name)

    def names(self) -> list[str]:
        self.load_builtins()
        return list(self.table)

    def model_types(self) -> list[str]:
        self.load_builtins()
        return sorted(self.model_type_names)

    def has_resolver(self, model_type: str) -> bool:
        self.load_builtins()
        return model_type in self._resolvers

    def resolve(self, model_type: str, model_path: str) -> str | None:
        return self.resolve_selection(model_type, model_path).parser

    def resolve_selection(self, model_type: str, model_path: str) -> ParserSelection:
        self.load_builtins()
        resolver = self._resolvers.get(model_type)
        value = self.model_type_names.get(model_type) if resolver is None else resolver(model_path)
        return value if isinstance(value, ParserSelection) else ParserSelection(value)

    def origin(self, name: str) -> str:
        self.load_builtins()
        return self._origins[name]

    def is_builtin(self, name: str) -> bool:
        return self._builtin(self.origin(name))

    @contextmanager
    def isolated(
        self, entries: Mapping[str, T] | None = None, *, fresh: bool = False
    ) -> Iterator["NameRegistry[T]"]:
        """Temporarily register test entries, optionally replaying built-in imports."""
        # Do not leave newly imported modules cached with their entries removed.
        if not fresh:
            self.load_builtins()
        tables = (
            self.table,
            self.model_type_names,
            self._origins,
            self._model_origins,
            self._resolvers,
        )
        snapshots = [table.copy() for table in tables]
        flags = self._loaded, self._loading
        modules = self.builtin_modules if fresh else ()
        saved = _detach_modules(modules)
        try:
            if fresh:
                for table in tables:
                    table.clear()
                self._loaded = self._loading = False
            if entries:
                for name, obj in entries.items():
                    self.register(name, obj, origin=f"isolated.{name}")
            yield self
        finally:
            for table, snapshot in zip(tables, snapshots):
                table.clear()
                table.update(snapshot)
            self._loaded, self._loading = flags
            _detach_modules(modules)
            sys.modules.update(saved)
            for name in modules:
                parent, _, attr = name.rpartition(".")
                if name in saved and parent in sys.modules:
                    setattr(sys.modules[parent], attr, saved[name])


def _detach_modules(roots: tuple[str, ...]) -> dict[str, ModuleType]:
    """Detach built-in modules and their children from Python's import cache."""
    if not roots:
        return {}
    prefixes = tuple(root + "." for root in roots)
    saved = {
        name: sys.modules.pop(name)
        for name in list(sys.modules)
        if name in roots or name.startswith(prefixes)
    }
    for name in roots:
        parent, _, attr = name.rpartition(".")
        if parent in sys.modules:
            vars(sys.modules[parent]).pop(attr, None)
    return saved
