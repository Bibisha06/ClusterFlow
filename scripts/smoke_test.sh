#!/usr/bin/env bash
set -euo pipefail

API_URL="${API_URL:-http://localhost:8000}"
SAMPLE_DIR="${SAMPLE_DIR:-sample_images}"
TIMEOUT_SECONDS="${SMOKE_TIMEOUT_SECONDS:-120}"

if [[ ! -d "$SAMPLE_DIR" ]]; then
  python scripts/make_sample_images.py --output-dir "$SAMPLE_DIR"
fi

job_response="$(curl -fsS -X POST "$API_URL/jobs" \
  -H 'Content-Type: application/json' \
  -d '{"name":"clusterflow-smoke-test"}')"
job_id="$(python -c 'import json,sys; print(json.load(sys.stdin)["job_id"])' <<<"$job_response")"

upload_args=()
for image in "$SAMPLE_DIR"/*.jpg; do
  [[ -f "$image" ]] && upload_args+=(-F "files=@$image")
done
if [[ ${#upload_args[@]} -eq 0 ]]; then
  echo "No JPEG samples found in $SAMPLE_DIR" >&2
  exit 1
fi
curl -fsS -X POST "$API_URL/jobs/$job_id/images" "${upload_args[@]}"
echo

for ((elapsed = 0; elapsed < TIMEOUT_SECONDS; elapsed += 2)); do
  status="$(curl -fsS "$API_URL/jobs/$job_id")"
  state="$(python -c 'import json,sys; print(json.load(sys.stdin)["status"])' <<<"$status")"
  if [[ "$state" == "completed" ]]; then
    curl -fsS "$API_URL/jobs/$job_id/results"
    echo
    exit 0
  fi
  if [[ "$state" == "failed" ]]; then
    echo "$status" >&2
    exit 1
  fi
  sleep 2
done

echo "Job $job_id did not complete within ${TIMEOUT_SECONDS}s; a processing worker may not be running." >&2
exit 1
