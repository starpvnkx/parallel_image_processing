# Parallel Image Processing

Final project for **CDA 4125: Concepts of Parallel and Distributed Processing**.

This project measures how two parallel programming models perform on two image
processing kernels, compared with a sequential baseline. It looks at speedup,
scaling behavior, and synchronization/transfer overhead on single-channel
(grayscale) images.

The full assignment is in [docs/final_project_specification.pdf](docs/final_project_specification.pdf).
The plan, architecture, and milestones are in [ROADMAP.md](ROADMAP.md).

> **Status:** planning. No code has been written yet.

---

## What we implement

| Category  | Chosen operation                  | Rules (from the spec)                                                                 |
|-----------|-----------------------------------|---------------------------------------------------------------------------------------|
| Filtering | **3×3 Gaussian Blur**             | Kernel `[1 2 1; 2 4 2; 1 2 1] / 16`. Zero-padding at borders. Same output size. No renormalization of border weights. |
| Scaling   | **Bilinear Interpolation**        | 4-point weighted. Any scale factor, tested at **0.5×** (down) and **2.0×** (up). Out-of-bound coordinates clamp to edge pixels. |

| Implementation       | Model                                                                 |
|----------------------|-----------------------------------------------------------------------|
| Sequential (baseline)| Plain C, single thread. Reference output for correctness checks.      |
| **OpenMP**           | `#pragma omp parallel for` over outer rows, `static` vs `dynamic` scheduling, `p ∈ {1, 2, 4, 8}` threads. |
| **CUDA**             | 2D grid with `16×16` and `32×32` thread blocks, explicit boundary masking, global memory, separate kernel-only and transfer-inclusive timing. |

## Benchmark protocol

- **Inputs:** 2 photo classes (portrait, landscape) × 2 resolutions (512×512, 1024×1024) = 4 images.
- **Runs:** 1 untimed warm-up + 5 timed repetitions per configuration.
- **Reported:** median time and range (min–max).
- **Timing excludes:** disk I/O and color/format conversion.
- **CUDA:** reports both kernel-only time and host↔device-transfer-inclusive time.

## Requirements

- Linux, `gcc` with OpenMP support, `make`
- NVIDIA GPU with the CUDA Toolkit (`nvcc`) for the CUDA backend
- Python 3 (only for benchmark summaries/plots)
- Image I/O through the single-header [stb](https://github.com/nothings/stb) libraries (`stb_image.h`, `stb_image_write.h`), stored in the repository

## Build and run (planned interface)

```bash
make
```

```bash
./bin/imgproc --op blur  --backend seq  -i data/portrait_512.png -o out/blur.png
```

```bash
./bin/imgproc --op scale --factor 2.0 --backend omp --threads 8 --schedule dynamic -i data/landscape_1024.png -o out/up.png
```

```bash
./bin/imgproc --op scale --factor 0.5 --backend cuda --block 32 -i data/portrait_1024.png -o out/down.png
```

```bash
./scripts/run_benchmarks.sh
```

The interface above is the target design. The details are in [ROADMAP.md](ROADMAP.md).

## Deliverables

1. Source code for sequential, OpenMP, and CUDA versions of both operations
2. Benchmark results (CSV) for the full test matrix
3. Technical report (4–6 pages) in `docs/report/`
4. A live demo in class, including images outside the test set
