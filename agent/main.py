"""FastAPI application for the agent.

Run with the app factory, so configuration is read at start-up::

    uvicorn agent.main:create_app --factory --host 0.0.0.0 --port 8001
"""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from agent import __version__
from agent.api.routes import router
from agent import metrics
from agent.config import AgentSettings
from agent.observability import configure_logging, set_request_id
from agent.orchestrator import IrisAgent
from agent.tracing import TRACER

logger = logging.getLogger("agent.http")


def create_app(settings: AgentSettings | None = None, agent: IrisAgent | None = None) -> FastAPI:
    """Build the app. Reads the environment unless ``settings`` or ``agent`` is given."""
    if agent is None:
        settings = settings or AgentSettings.from_env()
        agent = IrisAgent.from_settings(settings)
    configure_logging(agent.settings.log_level)
    TRACER.configure()  # Role 4: MLflow tracing, on when MLFLOW_TRACKING_URI is set

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        logger.info("agent_started model=%s tool_mode=%s", agent.settings.ollama_model,
                    agent.settings.tool_mode.value)
        metrics.DEPENDENCIES.start(agent.dependency_status)
        yield
        metrics.DEPENDENCIES.stop()
        TRACER.flush()
        agent.close()

    app = FastAPI(
        title="Iris AI Agent",
        description="Natural-language assistant that calls the team's Iris /predict API as a tool (Role 2).",
        version=__version__,
        lifespan=lifespan,
    )
    app.state.agent = agent

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        request_id = set_request_id(request.headers.get("X-Request-ID"))
        path = metrics.route_label(request.url.path)
        started = time.perf_counter()
        metrics.HTTP_IN_FLIGHT.inc()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
        finally:
            elapsed = time.perf_counter() - started
            metrics.HTTP_IN_FLIGHT.dec()
            metrics.HTTP_REQUESTS.labels(method=request.method, path=path, status=str(status)).inc()
            metrics.HTTP_LATENCY.labels(method=request.method, path=path).observe(elapsed)
        response.headers["X-Request-ID"] = request_id
        logger.info("http_request method=%s path=%s status=%d duration_ms=%d", request.method,
                    request.url.path, response.status_code, elapsed * 1000)
        return response

    @app.get("/metrics", include_in_schema=False)
    def prometheus_metrics() -> Response:
        """Prometheus scrape endpoint (Role 4)."""
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    app.include_router(router)
    return app
