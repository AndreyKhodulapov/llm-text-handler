import asyncio
import logging
from uuid import UUID

from app.core.pipeline_logging import log_event
from app.graph.executor import execute_graph, save_snapshot_with_retry
from app.graph.graph import PipelineGraph
from app.graph.state import PipelineState, RunSnapshot
from app.repositories.document_repository import DocumentRepository
from app.repositories.run_repository import RunRepository


def process_run(
    run_id: UUID, graph: PipelineGraph[PipelineState], runs: RunRepository, documents: DocumentRepository,
) -> None:
    context = runs.get_context(run_id)
    stage = "snapshot_save"
    try:
        save_snapshot_with_retry(runs, RunSnapshot.reading_document(context))
        stage = "read_document"
        text = documents.read(context)
        stage = "create_run"
        state = PipelineState(text=text, context=context)
    except Exception as exc:
        failed = RunSnapshot.failed_before_graph(context, stage, exc)
        save_snapshot_with_retry(runs, failed)
        log_event(
            logging.ERROR, event="run_finished", run_id=run_id, status=failed.status,
            public_status=failed.to_response().status, stage=stage, error_type=failed.error,
        )
        return

    execute_graph(graph, state, runs)


async def run_worker(
    queue: asyncio.Queue[UUID], graph: PipelineGraph[PipelineState],
    runs: RunRepository, documents: DocumentRepository,
) -> None:
    while True:
        run_id = await queue.get()
        try:
            await asyncio.to_thread(process_run, run_id, graph, runs, documents)
        except Exception as exc:
            log_event(logging.ERROR, event="worker_error", run_id=run_id, error_type=type(exc).__name__)
        finally:
            queue.task_done()
