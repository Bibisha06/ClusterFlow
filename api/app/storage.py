from io import BytesIO
from urllib.parse import urlsplit

from minio import Minio
from minio.error import MinioException
from urllib3.exceptions import HTTPError

from app.config import get_settings


class StorageError(RuntimeError):
    pass


class ImageStorage:
    def __init__(self) -> None:
        settings = get_settings()
        self.bucket = settings.minio_bucket
        self.client = Minio(
            settings.minio_endpoint,
            access_key=settings.minio_access_key,
            secret_key=settings.minio_secret_key,
            secure=settings.minio_secure,
            region=settings.minio_region,
        )
        public = urlsplit(settings.minio_public_endpoint)
        self.public_client = Minio(
            public.netloc,
            access_key=settings.minio_access_key,
            secret_key=settings.minio_secret_key,
            secure=public.scheme == "https",
            region=settings.minio_region,
        )

    def ensure_bucket(self) -> None:
        if not self.client.bucket_exists(self.bucket):
            self.client.make_bucket(self.bucket)

    def put_image(self, key: str, data: bytes) -> None:
        try:
            self.client.put_object(
                self.bucket,
                key,
                BytesIO(data),
                length=len(data),
                content_type="image/jpeg",
            )
        except (MinioException, HTTPError) as exc:
            raise StorageError(f"Could not store image: {exc}") from exc

    def delete_image(self, key: str) -> None:
        try:
            self.client.remove_object(self.bucket, key)
        except (MinioException, HTTPError) as exc:
            raise StorageError(f"Could not remove image: {exc}") from exc

    def presigned_url(self, key: str) -> str:
        try:
            return self.public_client.presigned_get_object(self.bucket, key)
        except (MinioException, HTTPError) as exc:
            raise StorageError(f"Could not create image URL: {exc}") from exc

    def health_check(self) -> None:
        try:
            if not self.client.bucket_exists(self.bucket):
                raise StorageError(f"MinIO bucket {self.bucket!r} does not exist")
        except (MinioException, HTTPError) as exc:
            raise StorageError(f"MinIO health check failed: {exc}") from exc

    def get_image(self, key: str) -> bytes:
        """Download image bytes from MinIO."""
        try:
            response = self.client.get_object(self.bucket, key)
            try:
                return response.read()
            finally:
                response.close()
                response.release_conn()
        except (MinioException, HTTPError) as exc:
            raise StorageError(f"Could not download image: {exc}") from exc


storage = ImageStorage()
