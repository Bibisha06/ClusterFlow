import asyncio
import logging

from aiokafka import AIOKafkaProducer

from app.config import get_settings
from app.metrics import KAFKA_MESSAGES_PUBLISHED
from contracts.messages import ImageMessage

logger = logging.getLogger(__name__)


class KafkaPublisher:
    def __init__(self) -> None:
        settings = get_settings()
        self.bootstrap_servers = settings.kafka_bootstrap_servers
        self.topic = settings.kafka_topic
        self.retries = settings.kafka_retries
        self.backoff = settings.kafka_retry_backoff_seconds
        self.producer: AIOKafkaProducer | None = None

    async def start(self) -> None:
        last_error: Exception | None = None
        for attempt in range(1, self.retries + 1):
            candidate = AIOKafkaProducer(
                bootstrap_servers=self.bootstrap_servers,
                retry_backoff_ms=max(1, int(self.backoff * 1000)),
            )
            try:
                await candidate.start()
                self.producer = candidate
                return
            except Exception as exc:
                last_error = exc
                logger.warning(
                    "Kafka producer startup failed",
                    extra={
                        "attempt": attempt,
                        "max_attempts": self.retries,
                        "error": str(exc),
                    },
                )
                try:
                    await candidate.stop()
                except Exception as cleanup_error:
                    logger.warning(
                        "Kafka producer cleanup after startup failure failed",
                        extra={"error": str(cleanup_error)},
                    )
                if attempt < self.retries:
                    await asyncio.sleep(self.backoff * attempt)
        raise RuntimeError("Could not start Kafka producer after retries") from last_error

    async def stop(self) -> None:
        if self.producer is not None:
            await self.producer.stop()
            self.producer = None

    async def publish(self, message: ImageMessage) -> None:
        if self.producer is None:
            raise RuntimeError("Kafka producer is not started")
        payload = message.model_dump_json().encode("utf-8")
        last_error: Exception | None = None
        for attempt in range(1, self.retries + 1):
            try:
                await self.producer.send_and_wait(self.topic, payload)
                KAFKA_MESSAGES_PUBLISHED.inc()
                return
            except Exception as exc:
                last_error = exc
                logger.warning(
                    "Kafka message publish failed",
                    extra={
                        "attempt": attempt,
                        "max_attempts": self.retries,
                        "error": str(exc),
                    },
                )
                if attempt < self.retries:
                    await asyncio.sleep(self.backoff * attempt)
        raise RuntimeError("Could not publish Kafka message after retries") from last_error

    async def health_check(self) -> None:
        if self.producer is None:
            raise RuntimeError("Kafka producer is not started")
        metadata = await self.producer.client.fetch_all_metadata()
        if self.topic not in metadata.topics():
            raise RuntimeError(f"Kafka topic {self.topic!r} is not available")


publisher = KafkaPublisher()
