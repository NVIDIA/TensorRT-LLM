import asyncio
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, List, Mapping, Optional, Union

if TYPE_CHECKING:
    from .task_collection import TaskCollection


@dataclass
class ScaffoldingOutput:
    text: str
    token_ids: List[int]
    metadata: Optional[dict] = field(default=None)


class ScaffoldingResult:

    def __init__(self):
        super().__init__()
        self._id = str(uuid.uuid4())
        self.metadata: dict = {}
        self.aqueue = asyncio.Queue()
        #self.cur_output: GenerationResult = None
        self.outputs = []
        # only support one output for now, so use an empty obj to init
        self.outputs.append(ScaffoldingOutput("", []))
        self._done = False
        self.task_collections = None

    @property
    def id(self) -> str:
        """Unique identifier for this result, auto-generated at creation."""
        return self._id

    def set_output(self, output: Union[ScaffoldingOutput, Any]):
        if isinstance(output, ScaffoldingOutput):
            self.set_output_streaming(output)
        # terminate
        self.set_output_streaming(None)

    def set_output_streaming(self, output: Union[ScaffoldingOutput, Any]):
        self.aqueue.put_nowait(output)

    def set_task_collections(self, task_collections: Mapping[str,
                                                             "TaskCollection"]):
        self.task_collections = task_collections

    async def _aresult_step(self):
        # TODO: error handling or raise exception?
        obj = await self.aqueue.get()
        if obj is None:
            self._done = True
        else:  # obj is ScaffoldingOutput
            self.outputs[0] = obj

    def result(self, timeout: Optional[float] = None) -> "ScaffoldingResult":
        """Block until the request ends.

        Args:
            timeout: Maximum time to wait in seconds. None waits without a limit.

        Raises:
            TimeoutError: The request did not end before the timeout.
        """
        if not self._done:
            loop = asyncio.get_event_loop()
            future = asyncio.run_coroutine_threadsafe(self.aresult(), loop)
            try:
                future.result(timeout)
            finally:
                # A waiter left on the loop would take the outputs of a later call.
                future.cancel()
        return self

    async def aresult(self) -> "ScaffoldingResult":
        while not self._done:
            await self._aresult_step()
        return self

    def __await__(self):
        return self.aresult().__await__()

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self._done:
            raise StopAsyncIteration

        await self._aresult_step()
        return self
