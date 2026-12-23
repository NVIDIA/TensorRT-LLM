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

import asyncio
import logging
import threading
import traceback
from collections import deque
from dataclasses import dataclass
from typing import Any, Generator, List, Mapping, Union

from .controller import Controller, ParallelProcess
from .execution_scope import ExecutionScope, current_scope
from .result import ScaffoldingOutput, ScaffoldingResult
from .task import Task, TaskStatus
from .worker import Worker

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ScaffoldingRequest:
    prompt: str
    kwargs: Mapping[str, Any]
    controller: Controller
    result: "ScaffoldingResult"


class ScaffoldingLlm:

    def __init__(
        self,
        prototype_controller: Controller,
        workers: Mapping[str, Worker],  # map of role to worker instance,
        max_parallel_requests: int = 64,
    ):
        self.prototype_controller = prototype_controller
        self.workers = workers

        self.loop = self._get_loop()
        asyncio.set_event_loop(self.loop)
        self.task_queue = asyncio.Queue()
        self.main_loop_stop_event = asyncio.Event()
        self.shutdown_event = asyncio.Event()
        if self.own_loop:
            self._run_main_loop_thread()
        else:
            self._run_main_loop_coroutine()

        # For top scheduler
        self.running_req_count = 0
        self.max_parallel_requests = max_parallel_requests
        self.pending_queue = deque()

        self.output_task_collection = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.shutdown()

    def _get_loop(self):
        try:
            self.own_loop = False
            return asyncio.get_running_loop()
        except RuntimeError:
            self.own_loop = True
            return asyncio.new_event_loop()
        return None

    async def _handle_controller_generator(
            self,
            gen: Generator,
            request: ScaffoldingRequest | None = None) -> None:
        """Handle a controller generator, processing tasks and parallel processes."""
        for obj in gen:
            if isinstance(obj, ParallelProcess):
                await self._handle_parallel_process(obj, request)
            elif isinstance(obj, ScaffoldingOutput):
                if request is not None:
                    request.result.set_output_streaming(obj)
            else:
                await self._handle_task_list(obj, request)

    async def _handle_task_list(self,
                                tasks: List[Task],
                                request: ScaffoldingRequest = None):
        """Execute a list of tasks concurrently."""
        async_tasks = [
            asyncio.create_task(self.workers[task.worker_tag].run_task(task))
            for task in tasks
        ]
        statuses = await asyncio.gather(*async_tasks)
        for task, status in zip(tasks, statuses):
            task.worker_failed = status in (TaskStatus.WORKER_EXECEPTION,
                                            TaskStatus.WORKER_NOT_SUPPORTED)
            if task.streaming_output_flag:
                if request is not None and not task.worker_failed:
                    for output in task.streaming_output_list:
                        request.result.set_output_streaming(output)
                task.streaming_output_list = []

    async def _handle_parallel_process(self,
                                       tasks: ParallelProcess,
                                       request: ScaffoldingRequest = None):
        """Handle parallel execution of multiple generators.

        Creates a child :class:`ExecutionScope` for each branch so that
        downstream code (workers, tracers, replay) can distinguish
        concurrent branches.  Resources acquired under a child scope are
        automatically released when the branch completes.
        """
        parent_scope = current_scope.get()
        async_tasks = [
            asyncio.create_task(
                self._handle_branch(
                    sub_gen,
                    request if tasks.publish_output else None,
                    self._get_parallel_branch_scope(tasks, parent_scope, idx),
                )) for idx, sub_gen in enumerate(tasks.sub_gens)
        ]
        await asyncio.gather(*async_tasks)

    @staticmethod
    def _get_parallel_branch_scope(tasks: ParallelProcess,
                                   parent_scope: ExecutionScope,
                                   branch_index: int) -> ExecutionScope:
        if tasks.branch_paths is None:
            return parent_scope.child(branch_index)
        return parent_scope.with_branch_path(tasks.branch_paths[branch_index])

    async def _handle_branch(self, gen: Generator,
                             request: ScaffoldingRequest | None,
                             scope: ExecutionScope) -> None:
        """Run a single parallel branch under its own scope."""
        token = current_scope.set(scope)
        try:
            await self._handle_controller_generator(gen, request)
        finally:
            current_scope.reset(token)
            await self._notify_scope_end(scope)

    async def _notify_scope_end(self, scope: ExecutionScope):
        """Inform all workers that *scope* has finished."""
        for worker in self.workers.values():
            try:
                await worker.on_scope_end(scope.scope_id)
            except Exception:
                logger.warning(
                    "Worker %s.on_scope_end(%s) failed",
                    type(worker).__name__,
                    scope.scope_id,
                    exc_info=True,
                )

    async def _handle_single_request(self, request: ScaffoldingRequest):
        """Process a single scaffolding request.

        Sets :data:`current_scope` so that every downstream
        ``asyncio.create_task`` (workers, parallel sub-generators, etc.)
        inherits the per-request execution scope.
        """
        scope = ExecutionScope(request_id=request.result.id)
        token = current_scope.set(scope)
        try:
            gen = self._create_controller_generator(request)
            await self._handle_controller_generator(gen, request)
        except Exception as e:
            print(f'ScaffoldingLLM request exception: {e}')
            traceback.print_exc()
            request.result.set_output(None)
            raise
        finally:
            current_scope.reset(token)
            await self._notify_scope_end(scope)
            self.running_req_count -= 1
            self._maybe_schedule()

    def _create_controller_generator(self, request: ScaffoldingRequest):
        """Create a generator wrapper for the controller."""
        scaffolding_output = yield from request.controller.generate(
            request.prompt, **request.kwargs)

        if self.output_task_collection:
            request.result.set_task_collections(
                request.controller.task_collections)
        request.result.set_output(scaffolding_output)

    def _schedule_request(self, request: ScaffoldingRequest):
        """Schedule a single request for execution."""
        asyncio.create_task(self._handle_single_request(request))
        self.running_req_count += 1

    def _maybe_schedule(self, request: ScaffoldingRequest = None):
        """Schedule pending requests if capacity allows."""
        if self.shutdown_event.is_set():
            return

        if request is not None:
            self.pending_queue.append(request)

        while (self.running_req_count < self.max_parallel_requests
               and self.pending_queue):
            next_request = self.pending_queue.popleft()
            self._schedule_request(next_request)

    async def _handle_event_loop(self):
        """Main event handling loop."""
        while True:
            item = await self.task_queue.get()

            if item is None:
                return
            elif isinstance(item, ScaffoldingRequest):
                self._maybe_schedule(item)
            else:
                raise ValueError(
                    f'Unsupported task_queue item type: {type(item)}')

    async def _main_loop_async_func(self):
        """Main async loop function with reduced complexity."""
        handle_event_task = asyncio.create_task(self._handle_event_loop())
        await handle_event_task
        self.main_loop_stop_event.set()

    def _run_main_loop_coroutine(self):
        asyncio.run_coroutine_threadsafe(self._main_loop_async_func(),
                                         self.loop)

    def _run_main_loop_thread(self):

        def main_loop_thread():
            self.loop.run_until_complete(self._main_loop_async_func())

        self.main_loop_thread = threading.Thread(target=main_loop_thread)
        self.main_loop_thread.start()

    def generate_async(self, prompt: str) -> ScaffoldingResult:
        """Submit a prompt for asynchronous scaffolding execution.

        Args:
            prompt: The user prompt to process.

        Returns:
            A :class:`ScaffoldingResult` whose ``aresult()`` /
            ``result()`` methods block until execution completes.
            The result carries a unique :pyattr:`ScaffoldingResult.id`
            that workers can read via :data:`current_scope`.
        """
        result = ScaffoldingResult()

        async def put_request():
            try:
                request = ScaffoldingRequest(
                    prompt=prompt,
                    kwargs={},
                    result=result,
                    controller=self.prototype_controller.clone(),
                )
            except Exception as e:
                self.task_queue.put(None)
                print(
                    f"Error: build ScaffoldingRequest failed: {e} \n {traceback.format_exc()}"
                )
            else:
                await self.task_queue.put(request)

        asyncio.run_coroutine_threadsafe(put_request(), self.loop)

        return result

    def generate(
        self, prompts: Union[str, List[str]]
    ) -> Union[ScaffoldingResult, List[ScaffoldingResult]]:

        unbatched = not isinstance(prompts, list)
        batched_prompts = [prompts] if unbatched else prompts

        scaffolding_results = []
        for prompt in batched_prompts:
            scaffolding_results.append(self.generate_async(prompt))

        for scaffolding_result in scaffolding_results:
            scaffolding_result.result()

        return scaffolding_results[0] if unbatched else scaffolding_results

    def enable_output_task_collection(self):
        self.output_task_collection = True

    def shutdown(self, shutdown_workers=False):

        def shutdown_workers_func():
            for worker in self.workers.values():
                worker.shutdown()

        # Let the merge thread break
        async def stop_task_on_loop():
            await self.task_queue.put(None)
            await self.main_loop_stop_event.wait()
            for worker in self.workers.values():
                await worker.async_shutdown()

        asyncio.run_coroutine_threadsafe(stop_task_on_loop(), self.loop)

        if self.own_loop:
            self.main_loop_thread.join()
        else:
            # if we don't own the loop, we can't ensure the "stop_task_on_loop"
            # is finished, so we need to set the shutdown event to make sure the main loop
            # will not submit new tasks to workers.
            self.shutdown_event.set()

        if shutdown_workers:
            shutdown_workers_func()
