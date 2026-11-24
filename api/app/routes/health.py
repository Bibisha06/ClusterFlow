import asyncio
import logging

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.db import get_db
from app.kafka_producer import publisher
from app.storage import storage

logger = logging.getLogger(__name__)
router = APIRouter(tags=["health"])


@router.get("/health")
async def liveness() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/ready")
async def readiness(db: AsyncSession = Depends(get_db)) -> dict[str, object]:
    checks: dict[str, str] = {}
    try:
        await db.execute(text("SELECT 1"))
        checks["postgres"] = "ok"
    except Exception as exc:
        logger.exception("Postgres readiness check failed")
        checks["postgres"] = f"error: {exc}"

    try:
        await asyncio.to_thread(storage.health_check)
        checks["minio"] = "ok"
    except Exception as exc:
        logger.exception("MinIO readiness check failed")
        checks["minio"] = f"error: {exc}"

    try:
        await publisher.health_check()
        checks["kafka"] = "ok"
    except Exception as exc:
        logger.exception("Kafka readiness check failed")
        checks["kafka"] = f"error: {exc}"

    ready = all(status == "ok" for status in checks.values())
    if not ready:
        raise HTTPException(status_code=503, detail={"status": "not_ready", "checks": checks})
    return {"status": "ok", "checks": checks}
