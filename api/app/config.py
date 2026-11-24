from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql+asyncpg://clusterflow:clusterflow-dev-password@localhost:5432/clusterflow"
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_user: str = "clusterflow"
    postgres_password: str = "clusterflow-dev-password"
    postgres_db: str = "clusterflow"
    minio_endpoint: str = "localhost:9000"
    minio_access_key: str = "clusterflow"
    minio_secret_key: str = "clusterflow-dev-secret"
    minio_bucket: str = "images"
    minio_region: str = "us-east-1"
    minio_secure: bool = False
    minio_public_endpoint: str = "http://localhost:9000"
    kafka_bootstrap_servers: str = "localhost:29092"
    kafka_topic: str = "images"
    kafka_retries: int = Field(default=5, ge=1)
    kafka_retry_backoff_seconds: float = Field(default=0.5, ge=0)
    qdrant_url: str = "http://localhost:6333"
    vector_store: Literal["stub", "qdrant"] = "stub"
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    max_upload_size_mb: int = Field(default=10, ge=1)
    cors_origins: str = "*"
    log_level: str = "INFO"

    @property
    def cors_origin_list(self) -> list[str]:
        if self.cors_origins.strip() == "*":
            return ["*"]
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
