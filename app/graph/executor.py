import logging
from functools import partial
from time import sleep

from app.core.errors import RunStoreUnavailableError
from app.core.pipeline_logging import log_attempt, log_event, log_finished, log_node
from app.graph.graph import PipelineGraph
from app.graph.state import PipelineState, RunSnapshot
from app.repositories.run_repository import RunRepository


def save_snapshot_with_retry(store: RunRepository, snapshot: RunSnapshot) -> None:
    """Keep the same snapshot until storage recovers, without replaying a graph operation."""
    delay = 1
    while True:
        try:
            store.save_snapshot(snapshot)
            return
        except RunStoreUnavailableError:
            log_event(
                logging.WARNING, event="snapshot_retry", run_id=snapshot.context.run_id,
                status=snapshot.status, node=snapshot.current_node, retry_delay_seconds=delay,
            )
            sleep(delay)
            delay = min(delay * 2, 4)


def execute_graph(graph: PipelineGraph[PipelineState], state: PipelineState, store: RunRepository) -> RunSnapshot:
    """Run once and return the final snapshot without a separate storage read."""
    run_id = state.context.run_id
    stage = "graph"
    active_node = None

    def update(current: PipelineState, node: str | None) -> None:
        nonlocal stage, active_node
        if node is None:
            # Finalize after graph.run so failures outside a node can also be recorded.
            return
        active_node = node
        stage = "snapshot_save"
        save_snapshot_with_retry(store, RunSnapshot.from_state(current, node))
        stage = node
        current.on_attempt = partial(log_attempt, run_id, node)
        log_event(logging.INFO, event="node_started", run_id=run_id, node=node)

    error_type = None
    try:
        graph.run(state, on_update=update, on_step=partial(log_node, run_id))
        stage = "snapshot_save"
        snapshot = RunSnapshot.from_state(state, None)
        save_snapshot_with_retry(store, snapshot)
    except Exception as exc:
        # Callback failures can occur before the first trace. Never expose a partial result.
        error_type = type(exc).__name__
        state.stop_reason = "error"
        state.result = None
        snapshot = RunSnapshot.from_state(state, stage, error=error_type)
        try:
            save_snapshot_with_retry(store, snapshot)
        except Exception as save_error:
            log_event(
                logging.ERROR, event="snapshot_failed", run_id=run_id, error_type=type(save_error).__name__,
            )
    finally:
        state.on_attempt = None

    log_finished(state, snapshot, snapshot.to_response().status, active_node, error_type)
    return snapshot
