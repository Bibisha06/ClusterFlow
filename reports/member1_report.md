# Member 1: Image Processing and ML Report

## Status

| Work item | Status |
|---|---|
| Image decoding, EXIF orientation, RGB conversion, and bounded resizing | Complete |
| Pretrained CLIP and MobileNet embedding support | Complete; CPU inference executed |
| 512-dimensional output and L2-normalization verification | Complete for both models |
| Exact and near-duplicate detection | Complete: SHA-256 for exact byte equality, DCT pHash/Hamming distance for near duplicates |
| Synthetic resize, crop, and JPEG-compression dataset | Generated in memory and benchmarked |
| CLIP/MobileNet timing and duplicate-quality comparison | Complete; raw measurements saved as JSON |
| M3 upload API contract inspection | Contract available; runtime service unavailable |
| Upload-load tests at 1, 2, 4, and 8 workers | Blocked: API did not accept a local connection |
| Combined report from all team members | Pending other members' sections |

## Methodology and implementation

`contracts/ml.py` decodes images with Pillow, applies EXIF orientation, converts
to RGB, and bounds the longest dimension at 512 pixels without changing aspect
ratio. Model-specific pretrained transforms are applied before inference.
CLIP uses OpenCLIP ViT-B/32 with the `laion2b_s34b_b79k` weights. MobileNet uses
pretrained MobileNetV3-Small features, spatially pools them, and adaptively
reduces the feature vector to the shared 512-dimensional vector-store size.
Both outputs are L2-normalized.

Exact duplicate checks hash the original byte streams with SHA-256.
Near-duplicate checks compare 64-bit DCT perceptual hashes using Hamming
distance. The model benchmark generates six deterministic scenes and four
versions of each (original, resized, cropped, JPEG-compressed): 24 images.
All image pairs are scored; pairs from the same scene are positive and pairs
from different scenes are negative (36 positive, 240 negative pairs).

Timing is the single-image `embed` pipeline (decode/preprocess, model
transforms, inference, and pHash), measured after one model-load/warm-up call.
The benchmark selects the cosine and pHash cutoffs that maximize F1 on this
same synthetic dataset. The resulting quality scores are therefore exploratory
and in-sample, not an independent evaluation or production threshold.

## Model benchmark results

Environment: Python 3.13.3, PyTorch 2.15.0+cpu, torchvision 0.29.2+cpu,
OpenCLIP 4.2.2, CPU (CUDA unavailable). Weight files were already cached for
this recorded run.

| Model / detector | Vector size | Mean pipeline time (s/image) | Throughput (images/s) | Cutoff | Precision | Recall | F1 | Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CLIP cosine | 512 | 0.08606 | 11.62 | 0.94991 | 0.8000 | 0.6667 | 0.7273 | 0.9348 |
| MobileNet cosine | 512 | 0.01825 | 54.78 | 0.96784 | 1.0000 | 0.8611 | 0.9254 | 0.9819 |
| pHash (independent of model) | — | Included in pipeline | — | Hamming distance <= 10 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

For the 24 outputs, CLIP embedding norms ranged from 0.999999918 to
1.000000065; MobileNet norms ranged from 0.999999889 to 1.000000118. Both
models returned 512 dimensions for every image. Cached-weight load plus
warm-up took 4.58 s for CLIP and 0.15 s for MobileNet in this run.

These results favor MobileNet for speed and cosine duplicate quality on this
small generated set. The perfect pHash score is specific to these variants and
this tuned threshold; it does not establish performance on real-world photos.

## Tests and commands

| Command | Result |
|---|---|
| `python -m pip install -r requirements-ml.txt` | Succeeded |
| `python -m pytest tests/test_ml.py -q` | 8 passed |
| `python scripts/benchmark_models.py --scenes 6 --output reports/member1_model_benchmarks.json` | Completed; both pretrained models ran |
| `python -m compileall -q contracts/ml.py scripts/benchmark_models.py scripts/benchmark_api.py tests/test_ml.py` | Passed |
| `git diff --check` | Passed |

The JSON file includes environment details, per-image timings, vector sizes and
norm ranges, thresholds, and measured quality metrics.

## Upload API contract and blocked load benchmark

The API implementation is present in `api/app/routes/images.py`. Its
`POST /upload` contract accepts multipart field `file` and optional query
parameter `job_id`, returns HTTP 201 and `{job_id, image_id}`, and queues an
image event. The load generator uses this contract. The batch endpoint is
`POST /jobs/{job_id}/images` with multipart field `files`.

The local `/health` and `/ready` checks could not connect to `localhost:8000`.
Therefore no upload requests or 1/2/4/8-client measurements were produced.
Those measurements must be run when the API service is available. The project
also still has no M4 processing worker, so upload concurrency is not equivalent
to image-processing worker throughput.

## Limitations and conclusion

The model comparison used 24 procedural images and an in-sample threshold
search. It is not representative of a production image distribution, and
timings are CPU-specific. Benchmark quality should be repeated with a larger,
held-out, labeled dataset and the target deployment hardware. Upload
concurrency and the combined team report remain pending service availability
and the other members' report sections.
