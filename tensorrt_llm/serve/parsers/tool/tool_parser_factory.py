# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from .base_tool_parser import BaseToolParser
from .registry import MODEL_TYPE_TO_TOOL_PARSER, TOOL_PARSERS, resolve_auto_tool_parser

__all__ = ["MODEL_TYPE_TO_TOOL_PARSER", "ToolParserFactory", "resolve_auto_tool_parser"]

# Workers also read the live dictionary directly, before any factory call.
TOOL_PARSERS.load_builtins()


class ToolParserFactory:
    parsers = TOOL_PARSERS.table

    @staticmethod
    def create_tool_parser(
        tool_parser: str,
        *,
        grammar_constrained: bool = False,
        grammar_constrained_tools: frozenset[str] = frozenset(),
    ) -> BaseToolParser:
        try:
            tool_parser_class = ToolParserFactory.parsers[tool_parser.lower()]
        except KeyError as e:
            raise ValueError(
                f"Invalid tool_parser: {tool_parser}\n"
                f"Supported parsers: {list(ToolParserFactory.parsers.keys())}"
            ) from e
        parser = tool_parser_class()
        parser.grammar_constrained = grammar_constrained
        parser.grammar_constrained_tools = grammar_constrained_tools
        return parser
