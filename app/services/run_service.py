import asyncio
import logging
from uuid import UUID

from app.core.errors import EmptyUserNameError, RunServiceUnavailableError
from app.core.pipeline_logging import log_event
from app.core.settings import QueueSettings
from app.graph.extraction import validate_input
from app.graph.graph import PipelineGraph
from app.graph.state import PipelineState, RunContext, RunSnapshot
from app.repositories.document_repository import DocumentRepository
from app.repositories.run_repository import RunRepository
from app.services.worker import run_worker


class RunService:
    """Own the bounded queue and its workers on one event loop."""

    def __init__(
        self, graph: PipelineGraph[PipelineState], runs: RunRepository, documents: DocumentRepository,
        settings: QueueSettings = QueueSettings(),
    ) -> None:
        self._graph = graph
        self._runs = runs
        self._documents = documents
        self._worker_count = settings.workers
        self._queue = asyncio.Queue[UUID](maxsize=settings.queue_size)
        self._workers: list[asyncio.Task[None]] = []
        self._accepting = False
        self._submitting = 0
        self._submissions_done = asyncio.Event()
        self._submissions_done.set()

    @property
    def ready(self) -> bool:
        return self._accepting and any(not worker.done() for worker in self._workers)

    def start(self) -> None:
        if self._workers:
            raise RuntimeError("Обработчики уже запущены")
        self._workers = [
            asyncio.create_task(run_worker(self._queue, self._graph, self._runs, self._documents))
            for _ in range(self._worker_count)
        ]
        self._accepting = True

    async def stop(self) -> None:
        self._accepting = False
        await self._submissions_done.wait()
        await self._queue.join()
        # No worker is executing a thread by the time we cancel the idle consumers.
        for worker in self._workers:
            worker.cancel()
        await asyncio.gather(*self._workers, return_exceptions=True)
        self._workers.clear()

    async def submit(self, user_name: str, text: str) -> RunContext:
        validate_input(text)
        if not user_name.strip():
            raise EmptyUserNameError()
        if not self.ready:
            raise RunServiceUnavailableError("Приём заданий остановлен")
        # Reserve a queue slot before yielding to disk I/O.
        if self._queue.qsize() + self._submitting >= self._queue.maxsize:
            raise RunServiceUnavailableError("Очередь заполнена")

        context = RunContext(user_id=user_name)
        self._submitting += 1
        self._submissions_done.clear()
        try:
            await self._enqueue(context, text)
        except Exception as exc:
            log_event(logging.ERROR, event="submit_failed", run_id=context.run_id, error_type=type(exc).__name__)
            raise
        finally:
            self._submitting -= 1
            if not self._submitting:
                self._submissions_done.set()
        log_event(logging.INFO, event="run_queued", run_id=context.run_id, status="queued")
        return context

    async def _enqueue(self, context: RunContext, text: str) -> None:
        run_id = context.run_id
        write = asyncio.create_task(asyncio.to_thread(self._documents.save, context, text))
        try:
            await asyncio.shield(write)
        except asyncio.CancelledError:
            # The writing thread cannot be cancelled. Wait before removing its file.
            await asyncio.gather(write, return_exceptions=True)
            if not write.cancelled() and write.exception() is None:
                await self._discard_document(run_id)
            raise

        try:
            self._runs.register(context)
            try:
                self._queue.put_nowait(run_id)
            except Exception:
                self._runs.remove_queued(run_id)
                raise
        except Exception:
            await self._discard_document(run_id)
            raise

    async def _discard_document(self, run_id: UUID) -> None:
        try:
            await asyncio.to_thread(self._documents.delete, run_id)
        except OSError as exc:
            log_event(logging.ERROR, event="cleanup_failed", run_id=run_id, error_type=type(exc).__name__)

    def get(self, user_name: str, run_id: UUID) -> RunSnapshot | None:
        return self._runs.get(run_id, user_id=user_name)
