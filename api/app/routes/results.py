import asyncio
from collections import defaultdict
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db import get_db
from app.models import Image, Job
from app.schemas import JobResults, ResultGroup, ResultImage
from app.storage import StorageError, storage
from app.vector_store import get_job_points

router = APIRouter(tags=["results"])


@router.get("/jobs/{job_id}/results", response_model=JobResults)
async def get_job_results(job_id: UUID, db: AsyncSession = Depends(get_db)) -> JobResults:
    job = await db.get(Job, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.status != "completed":
        total_done = job.processed_images + job.failed_images
        percent = round(100.0 * total_done / job.total_images, 2) if job.total_images else 0.0
        raise HTTPException(
            status_code=409,
            detail={
                "message": "Job is not completed",
                "status": job.status,
                "total_images": job.total_images,
                "processed_images": job.processed_images,
                "failed_images": job.failed_images,
                "percent_complete": percent,
            },
        )

    images = list(
        await db.scalars(select(Image).where(Image.job_id == job_id).order_by(Image.created_at))
    )
    grouped: dict[int, list[Image]] = defaultdict(list)
    for image in images:
        if image.cluster_id is not None:
            grouped[image.cluster_id].append(image)

    if not grouped:
        try:
            points = await asyncio.to_thread(get_job_points, str(job_id))
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=503, detail=f"Vector store unavailable: {exc}") from exc
        by_id = {str(image.image_id): image for image in images}
        fallback_groups: dict[int, list[ResultImage]] = defaultdict(list)
        for point in points:
            point_image_id = str(point.get("image_id", ""))
            point_image = by_id.get(point_image_id)
            key = point.get("minio_key")
            if not isinstance(key, str):
                continue
            try:
                url = await asyncio.to_thread(storage.presigned_url, key)
            except StorageError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
            raw_cluster_id = point.get("cluster_id")
            cluster_id = raw_cluster_id if isinstance(raw_cluster_id, int) else -1
            fallback_groups[cluster_id].append(
                ResultImage(
                    image_id=UUID(point_image_id),
                    filename=point_image.filename if point_image else point_image_id,
                    url=url,
                )
            )
        return JobResults(
            job_id=job_id,
            groups=[
                ResultGroup(cluster_id=cluster_id, images=group_images)
                for cluster_id, group_images in sorted(fallback_groups.items())
            ],
            duplicate_groups=[],
        )

    response_groups: list[ResultGroup] = []
    try:
        for cluster_id, cluster_images in sorted(grouped.items()):
            result_images = []
            for image in cluster_images:
                result_images.append(
                    ResultImage(
                        image_id=image.image_id,
                        filename=image.filename,
                        url=await asyncio.to_thread(storage.presigned_url, image.minio_key),
                    )
                )
            response_groups.append(ResultGroup(cluster_id=cluster_id, images=result_images))
    except StorageError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return JobResults(job_id=job_id, groups=response_groups, duplicate_groups=[])
