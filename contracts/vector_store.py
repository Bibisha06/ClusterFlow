from qdrant_client import QdrantClient, models

COLLECTION_NAME = "embeddings"
VECTOR_SIZE = 512

client = QdrantClient(":memory:")
client.create_collection(
    collection_name=COLLECTION_NAME,
    vectors_config=models.VectorParams(size=VECTOR_SIZE, distance=models.Distance.COSINE),
)


def store_embedding(
    image_id: str,
    job_id: str,
    embedding: list[float],
    minio_key: str,
    cluster_id: int | None = None,
) -> None:
    client.upsert(
        collection_name=COLLECTION_NAME,
        points=[
            models.PointStruct(
                id=image_id,
                vector=embedding,
                payload={
                    "image_id": image_id,
                    "job_id": job_id,
                    "cluster_id": cluster_id,
                    "minio_key": minio_key,
                },
            )
        ],
    )


def search(embedding: list[float], top_k: int = 5) -> list[dict[str, object]]:
    points = client.search(
        collection_name=COLLECTION_NAME,
        query_vector=embedding,
        limit=top_k,
        with_payload=True,
    )
    return [
        {"score": point.score, **(point.payload or {})}
        for point in points
    ]


def get_job_points(job_id: str) -> list[dict[str, object]]:
    points, _ = client.scroll(
        collection_name=COLLECTION_NAME,
        scroll_filter=models.Filter(
            must=[
                models.FieldCondition(
                    key="job_id",
                    match=models.MatchValue(value=job_id),
                )
            ]
        ),
        with_payload=True,
        limit=1000,
    )
    return [point.payload or {} for point in points]
