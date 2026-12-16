
"""Application factory for the MachineMind API."""

import logging
import threading
import time
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse
from sqlalchemy import update
from sqlalchemy.exc import SQLAlchemyError

from api.routers import documents, health, investigations, machines, uploads
from api.security import require_api_key
from api.settings import Settings, get_settings
from db.models import Base, Investigation, utcnow
from db.session import make_engine, make_session_factory
from machinemind.agent.llm import OllamaClient

logger = logging.getLogger("machinemind.api")


def create_app(
    settings: Settings | None = None,
    resources=None,
    load_resources: bool = True,
) -> FastAPI:
    settings = settings or get_settings()

    key = (
        settings.api_key.get_secret_value()
        if settings.api_key
        else ""
    )

    if len(key) < 16 or key.lower().startswith("change"):
        raise RuntimeError(
            "API_KEY must be set in .env (at least 16 characters). "
            "Generate one with: "
            'python -c "import secrets; print(secrets.token_urlsafe(32))"'
        )

    logging.basicConfig(
        level=settings.log_level,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    settings.upload_dir.mkdir(parents=True, exist_ok=True)

    engine = make_engine(settings.database_url)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            if settings.auto_create_tables:
                Base.metadata.create_all(engine)

            with app.state.session_factory() as db:
                db.execute(
                    update(Investigation)
                    .where(
                        Investigation.status.in_(
                            ["queued", "running"]
                        )
                    )
                    .values(
                        status="failed",
                        error="Interrupted by server restart.",
                        finished_at=utcnow(),
                    )
                )
                db.commit()

        except SQLAlchemyError:
            logger.exception(
                "Database not ready at startup "
                "(did you run 'alembic upgrade head'?)"
            )

        if resources is not None:
            app.state.resources = resources

        elif load_resources:
            try:
                from machinemind.tools import Resources

                app.state.resources = Resources()
                logger.info("model artefacts loaded")

            except Exception:
                logger.exception(
                    "Could not load model artefacts; "
                    "ML endpoints will return 503"
                )

        yield
        engine.dispose()

    app = FastAPI(
        title="MachineMind API",
        version="0.1.0",
        lifespan=lifespan,
        description=(
            "Decision support only. Models are trained on "
            "synthetic data (AI4I 2020, CC BY 4.0)."
        ),
    )

    app.state.settings = settings
    app.state.engine = engine
    app.state.session_factory = make_session_factory(engine)
    app.state.resources = None
    app.state.run_lock = threading.Lock()

    app.state.llm = OllamaClient(
        base_url=settings.ollama_url,
        model=settings.ollama_model,
        timeout=settings.llm_timeout_s,
    )

    @app.middleware("http")
    async def timing_and_headers(request: Request, call_next):
        t0 = time.perf_counter()
        response = await call_next(request)
        ms = (time.perf_counter() - t0) * 1000

        response.headers["X-Process-Time-ms"] = f"{ms:.1f}"
        response.headers["X-Content-Type-Options"] = "nosniff"

        logger.info(
            "%s %s -> %s %.0fms",
            request.method,
            request.url.path,
            response.status_code,
            ms,
        )

        return response

    @app.exception_handler(SQLAlchemyError)
    async def db_error(request: Request, exc: SQLAlchemyError):
        logger.exception("database error")
        return JSONResponse(
            status_code=503,
            content={
                "detail": "Database error. Please try again."
            },
        )

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception):
        logger.exception("unhandled error")
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error."},
        )

    app.include_router(health.router)

    protected = [Depends(require_api_key)]

    for router in (
        machines.router,
        uploads.router,
        investigations.router,
        documents.router,
    ):
        app.include_router(
            router,
            dependencies=protected,
        )

    return app
