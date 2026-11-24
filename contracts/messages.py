from pydantic import BaseModel

TOPIC = "images"


class ImageMessage(BaseModel):
    job_id: str
    image_id: str
    minio_key: str
