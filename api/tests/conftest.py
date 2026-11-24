import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.db import get_db
from app.main import app
from app.models import Base


class MockStorage:
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    def put_image(self, key: str, data: bytes) -> None:
        self.objects[key] = data

    def delete_image(self, key: str) -> None:
        self.objects.pop(key, None)

    def presigned_url(self, key: str) -> str:
        return f"http://minio.test/images/{key}"

    def health_check(self) -> None:
        return None


class MockPublisher:
    def __init__(self) -> None:
        self.messages = []

    async def publish(self, message) -> None:
        self.messages.append(message)

    async def health_check(self) -> None:
        return None


@pytest_asyncio.fixture
async def test_client(monkeypatch):
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)

    async def override_get_db():
        async with session_factory() as session:
            yield session

    app.dependency_overrides[get_db] = override_get_db

    from app.routes import images as image_routes
    from app import kafka_producer

    mock_storage = MockStorage()
    mock_publisher = MockPublisher()
    monkeypatch.setattr(image_routes, "storage", mock_storage)
    monkeypatch.setattr(image_routes, "publisher", mock_publisher)
    monkeypatch.setattr(kafka_producer, "publisher", mock_publisher)

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        yield client, mock_storage, mock_publisher

    app.dependency_overrides.clear()
    await engine.dispose()
