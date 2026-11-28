import asyncio
import json
import logging
import os
import random
import signal
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

from aiokafka import AIOKafkaConsumer
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("dummy-worker")

IMAGES_PROCESSED_TOTAL = Counter(
    "images_processed_total",
    "Total number of images processed by the worker",
)
IMAGE_LATENCY_SECONDS = Histogram(
    "image_latency_seconds",
    "Image processing latency in seconds",
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)

_kafka_ready = False


class _MetricsHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/metrics":
            payload = generate_latest()
            self.send_response(200)
            self.send_header("Content-Type", CONTENT_TYPE_LATEST)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return

        if self.path == "/health":
            payload = b'{"status":"ok"}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return

        if self.path == "/ready":
            status = 200 if _kafka_ready else 503
            payload = b'{"status":"ok"}' if _kafka_ready else b'{"status":"not_ready"}'
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return

        self.send_response(404)
        self.end_headers()

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return


def _start_http_server(port: int) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer(("0.0.0.0", port), _MetricsHandler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    logger.info("Metrics and health server listening on :%d", port)
    return server


async def consume_loop(stop_event: asyncio.Event) -> None:
    global _kafka_ready
    bootstrap = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "kafka:9092")
    topic = os.getenv("KAFKA_TOPIC", "images")
    group_id = os.getenv("KAFKA_GROUP_ID", "clusterflow-workers")
    base_latency_ms = float(os.getenv("SIMULATED_LATENCY_MS", "50"))

    while not stop_event.is_set():
        consumer = AIOKafkaConsumer(
            topic,
            bootstrap_servers=bootstrap,
            group_id=group_id,
            auto_offset_reset="earliest",
            enable_auto_commit=False,
        )
        try:
            await consumer.start()
            _kafka_ready = True
            logger.info("Dummy worker connected to Kafka %s topic=%s group=%s", bootstrap, topic, group_id)

            while not stop_event.is_set():
                batch = await consumer.getmany(timeout_ms=1000, max_records=10)
                for _tp, messages in batch.items():
                    for msg in messages:
                        started = time.perf_counter()
                        try:
                            payload = json.loads(msg.value.decode("utf-8"))
                            logger.debug("Simulated processing image_id=%s", payload.get("image_id"))
                        except Exception:
                            logger.warning("Received non-JSON message on topic %s", topic)
                        jitter = random.uniform(0.8, 1.2)
                        await asyncio.sleep((base_latency_ms / 1000.0) * jitter)
                        elapsed = time.perf_counter() - started
                        IMAGE_LATENCY_SECONDS.observe(elapsed)
                        IMAGES_PROCESSED_TOTAL.inc()
                    await consumer.commit()
        except Exception as exc:
            _kafka_ready = False
            logger.warning("Kafka consumer error (%s); retrying in 5s", exc)
            await asyncio.sleep(5)
        finally:
            _kafka_ready = False
            try:
                await consumer.stop()
            except Exception:
                pass


async def main() -> None:
    port = int(os.getenv("METRICS_PORT", "8001"))
    server = _start_http_server(port)
    stop_event = asyncio.Event()

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass

    try:
        await consume_loop(stop_event)
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    asyncio.run(main())
