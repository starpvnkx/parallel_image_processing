# Roadmap

This document covers the project structure, the chosen operations and parallel
mechanisms, and the milestones for the project (simulated schedule:
**Nov 25 – Dec 3**).

Source of truth for requirements: [docs/final_project_specification.pdf](docs/final_project_specification.pdf).

---

## 1. Scope

The spec asks for **one filter**, **one scaling operation**, and **two parallel
mechanisms**, each compared against a sequential baseline. We build only what
the spec requires.

| Decision        | Choice                         |
|-----------------|--------------------------------|
| Filter          | 3×3 Gaussian Blur              |
| Scaling         | Bilinear Interpolation         |
| Mechanism A     | OpenMP (shared memory, CPU)    |
| Mechanism B     | CUDA (GPU)                     |
| Language        | C (C99) for host code, CUDA C for kernels |
| Image I/O       | `stb_image` / `stb_image_write` (outside timed regions) |

Out of scope: color images, other filters, Pthreads, MPI, GUIs.

---

## 2. Project structure

```
parallel_image_processing/
├── README.md
├── ROADMAP.md
├── Makefile                  # builds bin/imgproc (CUDA=0 builds the CPU-only version)
├── docs/
│   ├── final_project_specification.pdf
│   └── report/               # final 4–6 page technical report
├── include/
│   ├── image.h               # Image struct, load/save/alloc/free
│   ├── ops.h                 # function signatures for every operation × backend
│   └── timer.h               # wall-clock timer, median/range helpers
├── src/
│   ├── main.c                # command-line parsing, dispatch, warm-up + 5 reps, CSV output
│   ├── common/
│   │   ├── image.c           # stb load → grayscale uint8, save
│   │   └── timer.c
│   ├── sequential/
│   │   ├── gaussian_blur.c
│   │   └── bilinear.c
│   ├── openmp/
│   │   ├── gaussian_blur.c
│   │   └── bilinear.c
│   └── cuda/
│       ├── gaussian_blur.cu
│       └── bilinear.cu
├── third_party/
│   ├── stb_image.h
│   └── stb_image_write.h
├── data/                     # benchmark inputs (portrait/landscape × 512/1024) + extra demo images
├── scripts/
│   ├── run_benchmarks.sh     # runs the full test matrix → results/*.csv
│   ├── verify.sh             # compares every parallel output with the sequential output
│   └── summarize.py          # tables and plots for the report
├── results/                  # CSV files and plots (generated)
└── out/                      # output images (generated, git-ignored)
```

### Design principles

- **One image type everywhere.** `Image { int width, height; uint8_t *data; }`,
  single channel, row-major. Every backend takes `const Image *in` and writes to
  an already-allocated `Image *out`.
- **Same function shape for every backend.** For example:
  `gaussian_blur_seq(in, out)`, `gaussian_blur_omp(in, out, threads, schedule)`,
  `gaussian_blur_cuda(in, out, block, &timing)`. `main.c` picks one at run time.
- **I/O stays outside the kernels.** Loading, grayscale conversion, and saving
  happen in `common/` and are never inside a timed region.
- **The sequential version is the reference.** Each parallel output is checked
  against it.
- **One binary.** `bin/imgproc` with the flags `--op`, `--backend`, `--factor`,
  `--threads`, `--schedule`, `--block`, `--reps`, `--csv`.

---

## 3. Operations

### 3.1 Gaussian Blur (3×3)

```
        | 1 2 1 |
K = 1/16| 2 4 2 |
        | 1 2 1 |
```

- `out(x,y) = Σ K(i,j) · in(x+i, y+j)` for `i, j ∈ {-1, 0, 1}`.
- **Zero-padding:** any neighbor outside the image counts as `0`.
- **No renormalization:** border pixels still divide by 16. They come out darker,
  and that is the expected result.
- Integer arithmetic: sum the weighted values in an `int`, then
  `out = (sum + 8) / 16` (rounded). The result always fits in `[0, 255]`, so
  there is no clipping.
- Output size = input size.

### 3.2 Bilinear Interpolation

- Output size: `W' = round(W · s)`, `H' = round(H · s)`, with `s ∈ {0.5, 2.0}`
  (any positive `s` works).
- Coordinate mapping (pixel-center aligned):
  `sx = (x' + 0.5) / s − 0.5`, `sy = (y' + 0.5) / s − 0.5`.
- **Clamping:** `sx` is clamped to `[0, W−1]` and `sy` to `[0, H−1]`, so mappings
  outside the image use edge pixels.
- `x0 = floor(sx)`, `x1 = min(x0+1, W−1)`, `fx = sx − x0` (same for y).
- `out = (1−fx)(1−fy)·p00 + fx(1−fy)·p10 + (1−fx)fy·p01 + fx·fy·p11`, rounded and
  clamped to `[0, 255]`.
- `float` math on both CPU and GPU. A difference of at most 1 gray level from
  the sequential output is allowed on CUDA (because of FMA and rounding).

---

## 4. Parallel mechanisms

### 4.1 OpenMP

- `#pragma omp parallel for schedule(runtime)` on the **outer (row) loop**. The
  schedule is set with `omp_set_schedule` to `static` or `dynamic`.
- Threads: `p ∈ {1, 2, 4, 8}` via `omp_set_num_threads`.
- **No race conditions:** each iteration writes only to its own output row, and
  the input is read-only. No locks or atomics.
- **No false sharing:** threads write whole rows. Row widths (512, 1024, 256,
  2048 bytes) are multiples of the 64-byte cache line, so two threads never
  write to the same cache line. Local sums are kept in registers, not in shared
  arrays.

### 4.2 CUDA

- 2D grid: `dim3 block(B, B)` with `B ∈ {16, 32}`,
  `grid(ceil(W'/B), ceil(H'/B))`.
- **Boundary masking:** `if (x >= W' || y >= H') return;` and zero-padding
  checks for blur neighbors.
- Global memory only, with one thread per output pixel.
- Device buffers are allocated once, outside the timed region.
- **Timing with `cudaEvent`:**
  - *Kernel-only:* events around the kernel launch.
  - *Transfer-inclusive:* events around H2D copy + kernel + D2H copy.
- The warm-up run also absorbs CUDA context creation.
- Every CUDA call is checked with a `CUDA_CHECK` macro.

---

## 5. Benchmark matrix

| Dimension    | Values                                                    |
|--------------|-----------------------------------------------------------|
| Images       | portrait_512, landscape_512, portrait_1024, landscape_1024 |
| Operations   | blur, scale ×0.5, scale ×2.0                              |
| Sequential   | 1 configuration                                           |
| OpenMP       | p ∈ {1,2,4,8} × {static, dynamic} = 8 configurations      |
| CUDA         | block ∈ {16×16, 32×32} = 2 configurations (kernel-only + transfer-inclusive) |

**Total:** 4 images × 3 operations × 11 configurations = **132 cases**. Each case
has 1 warm-up and 5 timed runs.

- CPU timing: `omp_get_wtime()` / `clock_gettime(CLOCK_MONOTONIC)` around the
  operation call only.
- Each case writes one CSV row:
  `image,width,height,op,factor,backend,threads,schedule,block,median_ms,min_ms,max_ms[,kernel_median_ms,...]`.
- Derived metrics in the report: speedup `T_seq / T_par`, parallel efficiency
  `speedup / p` (OpenMP), and transfer overhead `T_incl − T_kernel` (CUDA).

---

## 6. Milestones (Nov 25 – Dec 3)

| # | Date            | Milestone                    | Deliverables / done when                                                                 |
|---|-----------------|------------------------------|------------------------------------------------------------------------------------------|
| M0 | **Nov 25**     | Project reset and planning   | Repository cleaned. `README.md` and `ROADMAP.md` written. Filters, mechanisms, and architecture fixed. |
| M1 | **Nov 26**     | Base setup                   | Directory layout, `Makefile`, `.gitignore`, stb headers, `Image` load/save + grayscale, timer, `main.c` skeleton. The 4 benchmark images prepared (exactly 512² and 1024²). |
| M2 | **Nov 27**     | Sequential baseline          | `gaussian_blur_seq` and `bilinear_seq` done. Outputs checked visually and on hand-computed small cases (borders, clamping, 0.5× and 2.0×). |
| M3 | **Nov 28**     | OpenMP implementation        | `*_omp` for both operations with static/dynamic and p ∈ {1,2,4,8}. Output identical to the sequential version. |
| M4 | **Nov 29 – 30**| CUDA implementation          | `*_cuda` for both operations, 16×16 and 32×32 blocks, masking, `cudaEvent` kernel-only and transfer-inclusive timing. `verify.sh` passes (blur exact, bilinear ≤ 1 gray level). |
| M5 | **Dec 1**      | Benchmarking                 | `run_benchmarks.sh` runs all 132 cases (1 warm-up + 5 reps). CSV in `results/`. `summarize.py` produces tables and plots (speedup, efficiency, transfer overhead). |
| M6 | **Dec 2**      | Technical report             | 4–6 page report in `docs/report/`: method, results, analysis of thread-launch overhead (512²), cache effects (1024²), static vs dynamic scheduling, and GPU transfer cost. |
| M7 | **Dec 3**      | Final review and defense     | Clean build from scratch, README brought up to date, demo with images outside the test set, final tag `v1.0`. |

---

## 7. Grading checklist (from the spec)

- [ ] **Correctness (20):** no clipping. Blur and scaling each work on their own. Parallel output matches sequential.
- [ ] **Implementation quality (25):** idiomatic OpenMP and CUDA. No races, deadlocks, or false sharing.
- [ ] **Benchmarking rigor (20):** I/O excluded from timing. 1 warm-up + 5 trials. Median and range. CUDA kernel and transfer times separate.
- [ ] **Report (20):** 4–6 pages of dense analysis.
- [ ] **Reproducibility and defense (15):** one-command build and benchmark run. Demo works on new images.
