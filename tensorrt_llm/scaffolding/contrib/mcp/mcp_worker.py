# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio
import json
from typing import List

from tensorrt_llm.scaffolding import TaskStatus, Worker

from .mcp_task import MCPCallTask, MCPListTask
from .mcp_utils import MCPClient


class MCPWorker(Worker):

    def __init__(
        self,
        mcp_clients: List,
    ):
        self.mcp_clients = mcp_clients

    @classmethod
    async def init_with_urls(cls, urls):
        clients = []
        try:
            for url in urls:
                client = MCPClient()
                await client.connect_to_streamable_http_server(server_url=url)
                clients.append(client)
        except BaseException:
            await asyncio.gather(*(client.cleanup() for client in clients),
                                 return_exceptions=True)
            raise
        return cls(clients)

    async def call_handler(self, task: MCPCallTask) -> TaskStatus:
        for mcp_client in self.mcp_clients:
            response = await mcp_client.list_tools()
            for tool in response.tools:
                if task.tool_name not in tool.name:
                    continue
                print(f"\ncall handler {tool.name} and {task.tool_name}\n")
                tool_name = task.tool_name
                args = json.loads(task.args)
                response = await mcp_client.call_tool(tool_name, args)
                task.output_str = response.content[0].text
                return TaskStatus.SUCCESS

    async def list_handler(self, task: MCPListTask) -> TaskStatus:
        result_tools = []
        for mcp_client in self.mcp_clients:
            response = await mcp_client.list_tools()
            result_tools.extend(response.tools)
        task.result_tools = result_tools
        return TaskStatus.SUCCESS

    async def async_shutdown(self) -> None:
        await asyncio.gather(*(client.cleanup() for client in self.mcp_clients))

    def shutdown(self) -> None:
        loop = next((client.loop
                     for client in self.mcp_clients if client.loop is not None),
                    None)
        if loop is None:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                asyncio.run(self.async_shutdown())
                return
        if loop.is_closed():
            return
        if loop.is_running():
            asyncio.run_coroutine_threadsafe(self.async_shutdown(), loop)
        else:
            loop.run_until_complete(self.async_shutdown())

    task_handlers = {MCPListTask: list_handler, MCPCallTask: call_handler}
