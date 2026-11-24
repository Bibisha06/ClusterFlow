import json
import logging
import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.db import engine
from app.metrics import MetricsMiddleware, metrics_endpoint
from app.models import Base
from app.routes import health, images, jobs, results
from app.kafka_producer import publisher
from app.storage import storage


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for field in ("attempt", "max_attempts", "error"):
            if hasattr(record, field):
                entry[field] = getattr(record, field)
        return json.dumps(entry)


logging.basicConfig(
    level=getattr(logging, get_settings().log_level.upper(), logging.INFO),
    format="%(message)s",
)
for handler in logging.getLogger().handlers:
    handler.setFormatter(JsonFormatter())


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)
        await asyncio.to_thread(storage.ensure_bucket)
        await publisher.start()
        yield
    finally:
        try:
            await publisher.stop()
        finally:
            await engine.dispose()


app = FastAPI(
    title="ClusterFlow API",
    description="Image dataset upload and processing orchestration API",
    version="1.0.0",
    lifespan=lifespan,
)
settings = get_settings()
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=settings.cors_origins.strip() != "*",
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(MetricsMiddleware)
app.include_router(jobs.router)
app.include_router(images.router)
app.include_router(results.router)
app.include_router(health.router)
app.add_api_route("/metrics", metrics_endpoint, methods=["GET"], include_in_schema=False)
