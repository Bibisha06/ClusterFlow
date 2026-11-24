import time

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from starlette.requests import Request
from starlette.responses import Response

API_REQUESTS = Counter(
    "api_requests_total",
    "Total HTTP requests handled by the ClusterFlow API",
    ("method", "path", "status"),
)
API_REQUEST_LATENCY = Histogram(
    "api_request_latency_seconds",
    "HTTP request latency in seconds",
    ("method", "path"),
)
IMAGES_UPLOADED = Counter(
    "images_uploaded_total",
    "Images successfully stored and recorded",
)
KAFKA_MESSAGES_PUBLISHED = Counter(
    "kafka_messages_published_total",
    "Image processing messages published to Kafka",
)
UPLOAD_LATENCY = Histogram(
    "upload_latency_seconds",
    "Image upload processing latency in seconds",
)


async def metrics_endpoint(_: Request) -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


class MetricsMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("path") == "/metrics":
            await self.app(scope, receive, send)
            return

        started = time.perf_counter()
        status_code = "500"

        async def send_with_metrics(message):
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = str(message["status"])
            await send(message)

        try:
            await self.app(scope, receive, send_with_metrics)
        finally:
            request = Request(scope)
            route = scope.get("route")
            path = route.path if route is not None else request.url.path
            API_REQUESTS.labels(request.method, path, status_code).inc()
            API_REQUEST_LATENCY.labels(request.method, path).observe(time.perf_counter() - started)
