from io import BytesIO

import pytest
from PIL import Image as PILImage


def jpeg_bytes() -> bytes:
    image = PILImage.new("RGB", (32, 32), color=(30, 120, 220))
    output = BytesIO()
    image.save(output, format="JPEG")
    return output.getvalue()


@pytest.mark.asyncio
async def test_create_job(test_client):
    client, _, _ = test_client
    response = await client.post("/jobs", json={"name": "integration"})

    assert response.status_code == 201
    job = response.json()
    assert job["status"] == "created"
    assert job["job_id"]

    detail = await client.get(f"/jobs/{job['job_id']}")
    assert detail.status_code == 200
    assert detail.json()["total_images"] == 0
    assert detail.json()["percent_complete"] == 0


@pytest.mark.asyncio
async def test_upload_stores_image_and_publishes_message(test_client):
    client, storage, publisher = test_client
    job_response = await client.post("/jobs", json={"name": "upload-test"})
    job_id = job_response.json()["job_id"]

    response = await client.post(
        f"/jobs/{job_id}/images",
        files=[("files", ("sample.png", jpeg_bytes(), "image/jpeg"))],
    )

    assert response.status_code == 200
    upload = response.json()
    image_id = upload["image_ids"][0]
    assert upload["failures"] == []
    assert len(storage.objects) == 1
    assert len(publisher.messages) == 1
    message = publisher.messages[0].model_dump()
    assert message == {
        "job_id": job_id,
        "image_id": image_id,
        "minio_key": f"images/{job_id}/{image_id}.jpg",
    }

    job = await client.get(f"/jobs/{job_id}")
    assert job.json()["status"] == "processing"
    assert job.json()["total_images"] == 1
    assert job.json()["queued_images"] == 1


@pytest.mark.asyncio
async def test_internal_status_endpoint_updates_job_counts(test_client):
    client, _, _ = test_client
    job_id = (await client.post("/jobs", json={})).json()["job_id"]
    uploaded = await client.post(
        f"/jobs/{job_id}/images",
        files=[("files", ("sample.jpg", jpeg_bytes(), "image/jpeg"))],
    )
    image_id = uploaded.json()["image_ids"][0]

    response = await client.patch(
        f"/internal/images/{image_id}/status",
        json={"status": "processed", "phash": "abcd", "cluster_id": 2},
    )

    assert response.status_code == 200
    assert response.json()["status"] == "processed"
    detail = await client.get(f"/jobs/{job_id}")
    assert detail.json()["processed_images"] == 1
    assert detail.json()["percent_complete"] == 100
    assert detail.json()["status"] == "completed"


@pytest.mark.asyncio
async def test_multi_upload_reports_partial_file_failures(test_client):
    client, storage, publisher = test_client
    job_id = (await client.post("/jobs", json={})).json()["job_id"]

    response = await client.post(
        f"/jobs/{job_id}/images",
        files=[
            ("files", ("valid.jpg", jpeg_bytes(), "image/jpeg")),
            ("files", ("invalid.jpg", b"not an image", "image/jpeg")),
        ],
    )

    assert response.status_code == 207
    body = response.json()
    assert len(body["image_ids"]) == 1
    assert body["failures"][0]["filename"] == "invalid.jpg"
    assert len(storage.objects) == 1
    assert len(publisher.messages) == 1
