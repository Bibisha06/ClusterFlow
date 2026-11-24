from typing import Any

import httpx
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import UnexpectedResponse

from app.config import get_settings


def get_job_points(job_id: str) -> list[dict[str, Any]]:
    settings = get_settings()
    if settings.vector_store.lower() == "stub":
        from contracts.vector_store import get_job_points as get_stub_job_points

        return get_stub_job_points(job_id)
    if settings.vector_store.lower() != "qdrant":
        raise ValueError("VECTOR_STORE must be either 'stub' or 'qdrant'")

    client = QdrantClient(url=settings.qdrant_url)
    results: list[dict[str, Any]] = []
    offset: Any = None
    try:
        while True:
            points, offset = client.scroll(
                collection_name="embeddings",
                scroll_filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="job_id",
                            match=models.MatchValue(value=job_id),
                        )
                    ]
                ),
                with_payload=True,
                limit=256,
                offset=offset,
            )
            results.extend(point.payload or {} for point in points)
            if offset is None:
                return results
    except (UnexpectedResponse, httpx.TransportError) as exc:
        raise RuntimeError(f"Qdrant query failed: {exc}") from exc
    finally:
        client.close()
