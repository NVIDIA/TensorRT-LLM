# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

import asyncio
from typing import Optional

from dotenv import load_dotenv
from mcp import ClientSession

from tensorrt_llm.scaffolding.mcp_client import open_mcp_session

load_dotenv()  # load environment variables from .env


class MCPClient:

    def __init__(self):
        self.session: Optional[ClientSession] = None
        self._session_task: asyncio.Task[None] | None = None
        self._close = asyncio.Event()

    @property
    def loop(self) -> asyncio.AbstractEventLoop | None:
        if self._session_task is None:
            return None
        return self._session_task.get_loop()

    async def list_tools(self):
        response = await self.session.list_tools()
        return response

    async def call_tool(self, tool_name, tool_args):
        result = await self.session.call_tool(tool_name, tool_args)
        return result

    async def connect_to_streamable_http_server(self, server_url: str) -> None:
        """Connect to an MCP server using Streamable HTTP transport."""
        if self._session_task is not None and not self._session_task.done():
            raise RuntimeError("MCP client already has an active session")
        self._close = asyncio.Event()
        ready = asyncio.get_running_loop().create_future()

        async def run_session() -> None:
            # Enter and exit the MCP transport's cancel scopes in the same task.
            async with open_mcp_session(server_url) as session:
                self.session = session
                ready.set_result(None)
                try:
                    await self._close.wait()
                finally:
                    self.session = None

        task = asyncio.create_task(run_session())
        self._session_task = task
        try:
            await asyncio.wait((ready, task),
                               return_when=asyncio.FIRST_COMPLETED)
            if task.done():
                task.result()
        except BaseException:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            self._session_task = None
            raise

    async def cleanup(self) -> None:
        """Close the MCP session on its owning event loop."""
        task = self._session_task
        if task is None or task.cancelled():
            return
        if task.done():
            task.result()
            return
        if task.get_loop() is not asyncio.get_running_loop():
            raise RuntimeError("MCP cleanup must run on the session event loop")
        self._close.set()
        await asyncio.wait((task, ))
        task.result()


async def main():
    if len(sys.argv) < 2:
        print("Usage: uv run client.py <URL of Streamable HTTP MCP server "
              "(i.e. http://127.0.0.1:8080/mcp)>")
        sys.exit(1)

    client = MCPClient()
    try:
        await client.connect_to_streamable_http_server(server_url=sys.argv[1])
    finally:
        await client.cleanup()


if __name__ == "__main__":
    import sys
    asyncio.run(main())
