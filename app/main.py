import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from typing import AsyncGenerator

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException

from app.api.errors import SafeHTTPErrorMiddleware, http_error_handler, server_error_response
from app.api.inner import router as inner_router
from app.api.v1 import V1_PREFIX
from app.api.v1.handlers import validation_error_handler
from app.api.v1.routes import RESULT_PATH, SUBMIT_PATH, router as v1_router
from app.core.errors import EmptyInputError, EmptyUserNameError
from app.core.pipeline_logging import graph_logging, log_event, log_failure
from app.core.settings import (
    LLMSettings, QueueSettings, documents_dir, pipeline_debug, pipeline_log_file, self_check_threshold,
)
from app.graph.pipeline import build_pipeline
from app.models.classifier import DocumentClassifier
from app.models.llm_healthcheck import check_llm_models
from app.repositories.document_repository import DocumentRepository
from app.repositories.run_repository import RunRepository
from app.services.run_service import RunService

PROJECT_DIR = Path(__file__).resolve().parents[1]


def _prepare_directories(documents: Path) -> None:
    from huggingface_hub.constants import HF_HUB_CACHE

    try:
        documents.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=documents):
            pass
    except OSError as exc:
        raise RuntimeError(f"Проверь права на запись в DOCUMENTS_DIR ({type(exc).__name__}).") from None
    try:
        # A populated cache may be mounted read-only.
        Path(HF_HUB_CACHE).mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise RuntimeError(f"Недоступен кэш Hugging Face ({type(exc).__name__}). Проверь HF_HOME.") from None


def _load_classifier() -> DocumentClassifier:
    started = perf_counter()
    log_event(logging.INFO, event="classifier_loading")
    classifier = DocumentClassifier.load()
    try:
        classifier.classify("На встрече обсудили задачи на неделю.")
    except Exception as exc:
        raise RuntimeError(f"Пробная классификация не удалась ({type(exc).__name__}).") from None
    log_event(logging.INFO, event="classifier_ready", duration_ms=round((perf_counter() - started) * 1000))
    return classifier


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    load_dotenv(PROJECT_DIR / ".env")
    with graph_logging(pipeline_log_file()):
        log_event(logging.INFO, event="startup")
        stage = "settings"
        try:
            generator = LLMSettings.from_env(graph=True, local=False)
            judge = generator.judge_from_env(local=False)
            queue = QueueSettings.from_env()
            directory = documents_dir()
            debug = pipeline_debug()
            threshold = self_check_threshold()
            stage = "directories"
            await asyncio.to_thread(_prepare_directories, directory)
            stage = "llm"
            await asyncio.to_thread(check_llm_models, generator, judge)
            stage = "classifier"
            classifier = await asyncio.to_thread(_load_classifier)
            stage = "build_pipeline"
            graph = build_pipeline(
                classifier, generator.create_client, judge_client_factory=judge.create_client, threshold=threshold,
            )
            stage = "workers"
            service = RunService(graph, RunRepository(), DocumentRepository(directory), queue)
            service.start()
        except Exception as exc:
            log_failure(stage, exc)
            raise

        try:
            app.state.run_service = service
            app.state.llm_settings = (generator, judge)
            app.state.debug = debug
            log_event(logging.INFO, event="ready", workers=queue.workers, queue_size=queue.queue_size)
            yield
        finally:
            log_event(logging.INFO, event="shutdown")
            await service.stop()
            del app.state.run_service
            del app.state.llm_settings
            del app.state.debug
            log_event(logging.INFO, event="stopped")


class TextHandlerAPI(FastAPI):
    def openapi(self) -> dict:
        schema = super().openapi()
        # FastAPI drops nulls from examples, but PipelineResponse requires this key.
        paths = schema["paths"]
        invalid = paths[V1_PREFIX + SUBMIT_PATH]["post"]["responses"]["422"]
        result = paths[V1_PREFIX + RESULT_PATH]["get"]["responses"]["200"]
        invalid["content"]["application/json"]["example"]["response"] = None
        result["content"]["application/json"]["examples"]["pending"]["value"]["response"] = None
        return schema


app = TextHandlerAPI(title="LLM Text Handler", lifespan=lifespan)
app.add_middleware(SafeHTTPErrorMiddleware)
app.add_exception_handler(HTTPException, http_error_handler)
for error in (RequestValidationError, EmptyInputError, EmptyUserNameError):
    app.add_exception_handler(error, validation_error_handler)
app.include_router(
    v1_router, prefix=V1_PREFIX, responses={500: server_error_response("Внутренняя ошибка сервиса")},
)
app.include_router(inner_router)
