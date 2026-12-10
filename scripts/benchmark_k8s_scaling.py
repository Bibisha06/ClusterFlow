#!/usr/bin/env python3
"""Run ClusterFlow end-to-end scaling benchmarks across 1, 2, 4, 8 Kubernetes worker replicas."""
import json
import subprocess
import sys
import time
from pathlib import Path

REPLICAS = [1, 2, 4, 8]
IMAGES_PER_RUN = 40
OUTPUT_PATH = Path("reports/member5_scaling_benchmarks.json")

IN_POD_BENCH_SCRIPT = r"""
import io, json, sys, time, urllib.request, urllib.parse
from PIL import Image, ImageDraw
import httpx

n_images = int(sys.argv[1])
api = "http://localhost:8000"
prom = "http://prometheus:9090"

def make_jpg(idx: int) -> bytes:
    img = Image.new("RGB", (256, 256), ((idx * 37) % 255, (idx * 73) % 255, (idx * 113) % 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle((20 + (idx % 5) * 10, 20, 120, 140), fill=(240, 60, 60))
    draw.ellipse((120, 60, 220, 180), fill=(60, 120, 240))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()

def prom_query(expr: str):
    url = f"{prom}/api/v1/query?query={urllib.parse.quote(expr)}"
    try:
        with urllib.request.urlopen(url, timeout=5) as resp:
            data = json.loads(resp.read().decode())
        res = data.get("data", {}).get("result", [])
        if not res:
            return None
        val = float(res[0]["value"][1])
        return None if (val != val) else round(val, 4)
    except Exception:
        return None

payloads = [(f"bench_{i:03d}.jpg", make_jpg(i)) for i in range(n_images)]

with httpx.Client(timeout=60.0) as client:
    r = client.post(f"{api}/jobs", json={"name": f"k8s-bench-{n_images}"})
    r.raise_for_status()
    job_id = r.json()["job_id"]

    t_upload_start = time.perf_counter()
    files = [("files", (name, data, "image/jpeg")) for name, data in payloads]
    r = client.post(f"{api}/jobs/{job_id}/images", files=files)
    r.raise_for_status()
    upload_s = time.perf_counter() - t_upload_start

    t_proc_start = time.perf_counter()
    peak_lag = 0.0
    peak_cpu = 0.0
    peak_mem_mb = 0.0

    for _ in range(300):
        st = client.get(f"{api}/jobs/{job_id}").json()
        lag = prom_query('sum(kafka_consumergroup_lag{topic="images"})')
        if lag is not None and lag > peak_lag:
            peak_lag = lag
        cpu = prom_query('sum(rate(container_cpu_usage_seconds_total{namespace="clusterflow",pod=~"worker-.*",container="worker"}[1m]))')
        if cpu is not None and cpu > peak_cpu:
            peak_cpu = cpu
        mem = prom_query('sum(container_memory_working_set_bytes{namespace="clusterflow",pod=~"worker-.*",container="worker"}) / 1048576')
        if mem is not None and mem > peak_mem_mb:
            peak_mem_mb = mem
        if st["status"] in ("completed", "failed"):
            break
        time.sleep(0.5)

    proc_s = time.perf_counter() - t_proc_start
    time.sleep(6)  # allow final Prometheus 5s scrape
    p50 = prom_query('histogram_quantile(0.50, sum(rate(image_latency_seconds_bucket[2m])) by (le))')
    p95 = prom_query('histogram_quantile(0.95, sum(rate(image_latency_seconds_bucket[2m])) by (le))')
    cpu_end = prom_query('sum(rate(container_cpu_usage_seconds_total{namespace="clusterflow",pod=~"worker-.*",container="worker"}[1m]))')
    if cpu_end is not None and cpu_end > peak_cpu:
        peak_cpu = cpu_end
    mem_end = prom_query('sum(container_memory_working_set_bytes{namespace="clusterflow",pod=~"worker-.*",container="worker"}) / 1048576')
    if mem_end is not None and mem_end > peak_mem_mb:
        peak_mem_mb = mem_end

    print(json.dumps({
        "job_id": job_id,
        "status": st["status"],
        "total_images": st["total_images"],
        "processed_images": st["processed_images"],
        "failed_images": st["failed_images"],
        "upload_seconds": round(upload_s, 3),
        "processing_seconds": round(proc_s, 3),
        "end_to_end_seconds": round(upload_s + proc_s, 3),
        "throughput_images_per_sec": round(st["processed_images"] / proc_s, 2) if proc_s > 0 else 0.0,
        "worker_p50_latency_s": p50,
        "worker_p95_latency_s": p95,
        "peak_kafka_lag": round(peak_lag, 1),
        "peak_worker_cpu_cores": round(peak_cpu, 3),
        "peak_worker_memory_mb": round(peak_mem_mb, 1),
    }))
"""


def run(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, text=True, capture_output=True, check=check)


def main() -> int:
    results = []
    for n in REPLICAS:
        print(f"=== Scaling worker deployment to {n} replica(s) ===", flush=True)
        run(["kubectl", "-n", "clusterflow", "scale", "deployment/worker", f"--replicas={n}"])
        rollout = run(
            ["kubectl", "-n", "clusterflow", "rollout", "status", "deployment/worker", "--timeout=180s"],
            check=False,
        )
        if rollout.returncode != 0:
            print(f"Warning: rollout for {n} replicas did not fully complete: {rollout.stderr}", flush=True)
            pods = run(["kubectl", "-n", "clusterflow", "get", "pods", "-l", "app=worker"], check=False).stdout
            print(pods, flush=True)
            results.append({"replicas": n, "status": "unschedulable_or_timeout", "pods": pods.strip()})
            continue

        # Allow Kafka consumer group rebalance & Prometheus discovery
        time.sleep(8)
        bench = run(
            ["kubectl", "-n", "clusterflow", "exec", "deployment/api", "--", "python", "-c", IN_POD_BENCH_SCRIPT, str(IMAGES_PER_RUN)],
            check=False,
        )
        if bench.returncode != 0:
            print(f"Benchmark failed for {n} replicas: {bench.stderr}", flush=True)
            results.append({"replicas": n, "status": "error", "error": bench.stderr.strip()})
            continue

        row = {"replicas": n, **json.loads(bench.stdout.strip().splitlines()[-1])}
        print(json.dumps(row), flush=True)
        results.append(row)

    # Restore default 2 replicas
    run(["kubectl", "-n", "clusterflow", "scale", "deployment/worker", "--replicas=2"], check=False)
    run(["kubectl", "-n", "clusterflow", "rollout", "status", "deployment/worker", "--timeout=120s"], check=False)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps({"images_per_run": IMAGES_PER_RUN, "runs": results}, indent=2) + "\n", encoding="utf-8")
    print(f"Saved results to {OUTPUT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
