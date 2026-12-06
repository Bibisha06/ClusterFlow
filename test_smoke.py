#!/usr/bin/env python3
"""Smoke test for ClusterFlow end-to-end pipeline."""
import asyncio
import json
import sys
import os
import time
from pathlib import Path
import httpx

API_URL = "http://localhost:8000"
SAMPLE_DIR = Path("sample_images")
TIMEOUT_SECONDS = 300  # CLIP model load in a fresh worker takes ~2-3 min

async def main():
    # Generate sample images if needed
    if not SAMPLE_DIR.exists():
        print("Generating sample images...")
        # Import and run the sample generator
        sys.path.insert(0, "scripts")
        from make_sample_images import main as gen_main
        await gen_main(["--output-dir", str(SAMPLE_DIR)])

    async with httpx.AsyncClient(timeout=30.0) as client:
        # Create job
        print("Creating job...")
        r = await client.post(f"{API_URL}/jobs", json={"name": "clusterflow-smoke-test"})
        r.raise_for_status()
        job = r.json()
        job_id = job["job_id"]
        print(f"Created job: {job_id}")

        # Upload images
        print("Uploading images...")
        files = []
        for image_path in SAMPLE_DIR.glob("*.jpg"):
            files.append(("files", (image_path.name, open(image_path, "rb"), "image/jpeg")))

        if not files:
            print("No JPEG samples found", file=sys.stderr)
            return 1

        r = await client.post(f"{API_URL}/jobs/{job_id}/images", files=files)
        r.raise_for_status()
        print(f"Upload response: {r.json()}")

        # Poll for completion
        print("Polling for completion...")
        for elapsed in range(0, TIMEOUT_SECONDS, 2):
            r = await client.get(f"{API_URL}/jobs/{job_id}")
            r.raise_for_status()
            job = r.json()
            state = job["status"]
            print(f"  [{elapsed}s] Job status: {state}")

            if state == "completed":
                r = await client.get(f"{API_URL}/jobs/{job_id}/results")
                r.raise_for_status()
                results = r.json()
                print("Results:", json.dumps(results, indent=2))
                return 0
            elif state == "failed":
                print(f"Job failed: {job}", file=sys.stderr)
                return 1

            await asyncio.sleep(2)

        print(f"Job {job_id} did not complete within {TIMEOUT_SECONDS}s", file=sys.stderr)
        return 1

if __name__ == "__main__":
    sys.exit(asyncio.run(main()))