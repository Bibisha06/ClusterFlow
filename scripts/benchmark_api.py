import argparse
import concurrent.futures
import json
import mimetypes
import statistics
import time
import uuid
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen


def post_json(url: str, payload: dict[str, str]) -> dict[str, object]:
    request = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=30) as response:
        return json.loads(response.read())


def upload_one(
    base_url: str, job_id: str, image_path: Path, image_bytes: bytes
) -> float:
    boundary = f"clusterflow-{uuid.uuid4().hex}"
    content_type = mimetypes.guess_type(image_path.name)[0] or "application/octet-stream"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{image_path.name}"\r\n'
        f"Content-Type: {content_type}\r\n\r\n"
    ).encode() + image_bytes + f"\r\n--{boundary}--\r\n".encode()
    request = Request(
        f"{base_url.rstrip('/')}/upload?{urlencode({'job_id': job_id})}",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    started = time.perf_counter()
    with urlopen(request, timeout=60) as response:
        result = json.loads(response.read())
        if response.status != 201 or "image_id" not in result:
            raise RuntimeError(f"Upload failed: HTTP {response.status}: {result}")
    return time.perf_counter() - started


def run_level(
    base_url: str,
    image_files: list[tuple[Path, bytes]],
    workers: int,
    requests_per_worker: int,
) -> dict[str, float | int]:
    job = post_json(f"{base_url.rstrip('/')}/jobs", {"name": f"load-{workers}-workers"})
    job_id = str(job["job_id"])
    inputs = [
        image_files[index % len(image_files)]
        for index in range(workers * requests_per_worker)
    ]
    started = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        durations = list(
            executor.map(
                lambda item: upload_one(base_url, job_id, item[0], item[1]),
                inputs,
            )
        )
    elapsed = time.perf_counter() - started
    ordered = sorted(durations)
    return {
        "workers": workers,
        "requests": len(durations),
        "elapsed_seconds": elapsed,
        "requests_per_second": len(durations) / elapsed,
        "mean_latency_seconds": statistics.mean(durations),
        "p50_latency_seconds": ordered[int(0.50 * (len(ordered) - 1))],
        "p95_latency_seconds": ordered[int(0.95 * (len(ordered) - 1))],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Load-test the existing image upload API with concurrent clients"
    )
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--image-dir", type=Path, default=Path("sample_images"))
    parser.add_argument("--requests-per-worker", type=int, default=5)
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.requests_per_worker < 1 or any(workers < 1 for workers in args.workers):
        parser.error("worker and request counts must be positive")
    image_files = [
        (path, path.read_bytes())
        for path in sorted(args.image_dir.glob("*"))
        if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    ]
    if not image_files:
        parser.error(f"No supported images found in {args.image_dir}")

    results = [
        run_level(args.base_url, image_files, workers, args.requests_per_worker)
        for workers in args.workers
    ]
    rendered = json.dumps(results, indent=2)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
