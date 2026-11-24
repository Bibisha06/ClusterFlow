import asyncio
import logging
import warnings
from datetime import datetime, timezone
from io import BytesIO
from time import perf_counter
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, File, HTTPException, Query, Response, UploadFile
from fastapi.responses import RedirectResponse
from PIL import Image as PILImage
from PIL import ImageOps, UnidentifiedImageError
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.db import get_db
from app.kafka_producer import KafkaPublisher, publisher
from app.metrics import IMAGES_UPLOADED, UPLOAD_LATENCY
from app.models import Image, Job
from app.schemas import ImageMetadata, MultiUploadResponse, SingleUploadResponse, UploadFailure
from app.storage import StorageError, ImageStorage, storage
from contracts.messages import ImageMessage

logger = logging.getLogger(__name__)
router = APIRouter(tags=["images"])
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp"}
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}


class UploadRejected(ValueError):
    pass


class UploadQueueError(RuntimeError):
    pass


async def _prepare_image(upload: UploadFile) -> tuple[bytes, int]:
    settings = get_settings()
    max_bytes = settings.max_upload_size_mb * 1024 * 1024
    if upload.content_type not in ALLOWED_CONTENT_TYPES:
        raise UploadRejected("Only JPEG, PNG, and WebP images are accepted")
    source = await upload.read(max_bytes + 1)
    if not source:
        raise UploadRejected("The uploaded file is empty")
    if len(source) > max_bytes:
        raise UploadRejected(f"Image exceeds the {settings.max_upload_size_mb} MB limit")

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", PILImage.DecompressionBombWarning)
            with PILImage.open(BytesIO(source)) as image:
                if image.format not in ALLOWED_FORMATS:
                    raise UploadRejected("File content is not a supported image format")
                image.load()
                converted = ImageOps.exif_transpose(image).convert("RGB")
                output = BytesIO()
                converted.save(output, format="JPEG", quality=90, optimize=True)
    except UploadRejected:
        raise
    except (UnidentifiedImageError, OSError, ValueError, PILImage.DecompressionBombError,
            PILImage.DecompressionBombWarning) as exc:
        raise UploadRejected("Image file could not be decoded") from exc

    return output.getvalue(), len(source)


async def _upload_one(
    upload: UploadFile,
    job_id: UUID,
    db: AsyncSession,
    image_storage: ImageStorage,
    kafka: KafkaPublisher,
) -> UUID:
    started = perf_counter()
    key: str | None = None
    try:
        jpeg_bytes, original_size = await _prepare_image(upload)
        image_id = uuid4()
        key = f"images/{job_id}/{image_id}.jpg"
        await asyncio.to_thread(image_storage.put_image, key, jpeg_bytes)

        image = Image(
            image_id=image_id,
            job_id=job_id,
            filename=upload.filename or "upload.jpg",
            content_type="image/jpeg",
            size_bytes=original_size,
            minio_key=key,
            status="queued",
        )
        job = await db.scalar(select(Job).where(Job.job_id == job_id).with_for_update())
        if job is None:
            await asyncio.to_thread(image_storage.delete_image, key)
            raise HTTPException(status_code=404, detail="Job not found")
        db.add(image)
        job.total_images += 1
        job.status = "processing"
        job.updated_at = datetime.now(timezone.utc)
        job.completed_at = None
        try:
            await db.commit()
        except SQLAlchemyError:
            await db.rollback()
            try:
                await asyncio.to_thread(image_storage.delete_image, key)
            except StorageError:
                logger.exception("Could not clean up image after database failure")
            raise

        IMAGES_UPLOADED.inc()
        try:
            await kafka.publish(
                ImageMessage(job_id=str(job_id), image_id=str(image_id), minio_key=key)
            )
        except RuntimeError as exc:
            image.status = "failed"
            image.error = f"Kafka publish failed: {exc}"
            image.processed_at = datetime.now(timezone.utc)
            job.failed_images += 1
            if job.failed_images + job.processed_images >= job.total_images:
                job.status = "failed" if job.processed_images == 0 else "completed"
                job.completed_at = image.processed_at
            await db.commit()
            raise UploadQueueError("Image was stored but processing could not be queued") from exc
        return image_id
    finally:
        UPLOAD_LATENCY.observe(perf_counter() - started)


@router.post("/jobs/{job_id}/images", response_model=MultiUploadResponse)
async def upload_images(
    job_id: UUID,
    response: Response,
    files: list[UploadFile] = File(...),
    db: AsyncSession = Depends(get_db),
) -> MultiUploadResponse:
    if not files:
        raise HTTPException(status_code=422, detail="At least one file is required")
    if await db.get(Job, job_id) is None:
        raise HTTPException(status_code=404, detail="Job not found")

    image_ids: list[UUID] = []
    failures: list[UploadFailure] = []
    for upload in files:
        try:
            image_ids.append(await _upload_one(upload, job_id, db, storage, publisher))
        except UploadQueueError as exc:
            failures.append(UploadFailure(filename=upload.filename or "upload", error=str(exc)))
        except UploadRejected as exc:
            failures.append(UploadFailure(filename=upload.filename or "upload", error=str(exc)))
        except StorageError as exc:
            await db.rollback()
            failures.append(UploadFailure(filename=upload.filename or "upload", error=str(exc)))
        except SQLAlchemyError as exc:
            await db.rollback()
            logger.exception("Database failure while storing uploaded image")
            failures.append(
                UploadFailure(filename=upload.filename or "upload", error="Database error")
            )
    if failures:
        response.status_code = 207
    return MultiUploadResponse(job_id=job_id, image_ids=image_ids, failures=failures)


@router.post("/upload", response_model=SingleUploadResponse, status_code=201)
async def upload_one_image(
    file: UploadFile = File(...),
    job_id: UUID | None = Query(default=None),
    db: AsyncSession = Depends(get_db),
) -> SingleUploadResponse:
    if job_id is None:
        job = Job(name=file.filename or "single image upload")
        db.add(job)
        await db.commit()
        await db.refresh(job)
        job_id = job.job_id
    elif await db.get(Job, job_id) is None:
        raise HTTPException(status_code=404, detail="Job not found")

    try:
        image_id = await _upload_one(file, job_id, db, storage, publisher)
    except UploadQueueError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except UploadRejected as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except StorageError as exc:
        await db.rollback()
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except SQLAlchemyError as exc:
        await db.rollback()
        logger.exception("Database failure while storing uploaded image")
        raise HTTPException(status_code=500, detail="Could not store image metadata") from exc
    return SingleUploadResponse(job_id=job_id, image_id=image_id)


@router.get("/images/{image_id}", response_model=ImageMetadata)
async def get_image(image_id: UUID, db: AsyncSession = Depends(get_db)) -> Image:
    image = await db.get(Image, image_id)
    if image is None:
        raise HTTPException(status_code=404, detail="Image not found")
    return image


@router.get("/images/{image_id}/file")
async def get_image_file(
    image_id: UUID,
    db: AsyncSession = Depends(get_db),
) -> RedirectResponse:
    image = await db.get(Image, image_id)
    if image is None:
        raise HTTPException(status_code=404, detail="Image not found")
    try:
        url = await asyncio.to_thread(storage.presigned_url, image.minio_key)
    except StorageError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return RedirectResponse(url=url, status_code=307)
