# Roadmap

This document covers how the project is organized, what we chose to build,
and the milestones (simulated schedule: **Nov 25 – Dec 3**).

The requirements come from [final_project_specification.pdf](final_project_specification.pdf).
How to run everything is in [RUNNING.md](RUNNING.md).

---

## 1. What we chose

The spec asks for exactly one filter, one scaling operation, and two parallel
methods.

| Choice          | What we use                 |
|-----------------|-----------------------------|
| Filter          | 3×3 Laplacian sharpen       |
| Scaling         | Nearest-neighbor resampling |
| Parallel method | OpenMP (CPU threads)        |
| Parallel method | CUDA (GPU)                  |

We keep it simple: plain C, one file per program, one compile command each,
no Makefile, no extra libraries besides `stb_image`.

---

## 2. Project structure

```
parallel_image_processing/
├── README.md               # overview and links to the docs
├── docs/
│   ├── RUNNING.md          # how to compile, run and benchmark
│   ├── ROADMAP.md          # this file
│   ├── IMAGE_SOURCES.md    # where the test images come from
│   ├── report/             # final report (.docx)
│   ├── presentation/       # class presentation (.pptx)
│   └── final_project_specification.pdf
├── images/                 # test images (portrait/landscape, 512 and 1024)
├── stb/
│   ├── stb_image.h         # loads PNG/JPG
│   └── stb_image_write.h   # saves PNG
├── openmp/
│   ├── laplacian_sharpen.c # sequential + OpenMP sharpen, timing, output check
│   └── nearest_neighbor.c  # sequential + OpenMP resize, timing, output check
├── cuda/
│   ├── laplacian_sharpen.cu # sequential + CUDA sharpen, timing, output check
│   └── nearest_neighbor.cu # sequential + CUDA resize, timing, output check
├── run_benchmarks.sh       # compiles all programs, runs them on every image → results/
├── summarize_results.py    # reads results/*.txt → results/summary.md (tables)
├── make_charts.py          # reads results/*.txt → results/charts/*.png (needs matplotlib)
└── results/
    ├── system.txt          # CPU, GPU, governor and compiler versions of the run
    ├── <method>_<operation>_<image>.txt   # full output of each program run
    ├── summary.md          # all results in tables, used for the report
    ├── charts/             # OpenMP speedup, CUDA speedup, CUDA block size
    └── images/             # output images (not committed)
```

Each program has the same shape:

```c
void laplacian_sharpen_sequential(const unsigned char *in, unsigned char *out, int w, int h);
void laplacian_sharpen_openmp(const unsigned char *in, unsigned char *out, int w, int h);

int main(int argc, char **argv)
{
    // 1. load the image as grayscale
    // 2. time the sequential version (1 warm-up + 5 runs)
    // 3. time the parallel version for every configuration
    // 4. print median, min, max and speedup
    // 5. check the outputs match, save the result image
}
```

The sequential function is copied into each file so every program can run
on its own and compare against its own baseline.

---

## 3. How the operations work

### Laplacian sharpen

Kernel (center 5, cross −1):

```
 0 -1  0
-1  5 -1
 0 -1  0
```

For each pixel `(x, y)`:

```
sum = 0
for dy in -1..1:
    for dx in -1..1:
        if (x+dx, y+dy) is inside the image:
            sum += weight[dy][dx] * in[y+dy][x+dx]
out[y][x] = clamp(sum, 0, 255)
```

- Pixels outside the image add `0` (zero-padding).
- The weights are never changed at the borders (the spec forbids
  renormalizing).
- The sum can be anywhere from `-4 × 255` to `5 × 255`, so it is limited to
  0..255 (saturation). The image size never changes.
- Border pixels come out brighter: a missing neighbor subtracts nothing, so
  `5 × pixel` dominates. The corners usually become 255.

### Nearest-neighbor resampling

For a scale factor `s` (0.5 or 2.0), the output is `round(w × s)` ×
`round(h × s)`. For each output pixel `(x, y)`:

```
src_x = floor((x + 0.5) / s)       // input pixel that contains this pixel's center
src_y = floor((y + 0.5) / s)
clamp src_x to [0, w-1] and src_y to [0, h-1]   // edge pixels outside the image
out[y][x] = in[src_y][src_x]
```

- At 2.0×, every input pixel is copied into a 2×2 block.
- At 0.5×, every output pixel takes the bottom-right pixel of each 2×2 input
  block (`src_x = 2x + 1`).
- Pixel values are only copied, never computed, so the output is exact and
  nothing can be clipped.

---

## 4. How we parallelize

### OpenMP

- Put `#pragma omp parallel for` on the outer loop (rows), so each thread gets a
  set of rows.
- Test 1, 2, 4 and 8 threads with `omp_set_num_threads(p)`.
- Test `schedule(static)` and `schedule(dynamic)`, using
  `schedule(runtime)` + `omp_set_schedule(...)` so one function covers both.
- No locks are needed: every thread writes different output pixels, and the
  input is only read.
- No false sharing: output buffers are allocated with `aligned_alloc(64, ...)`,
  so with widths of 512 and 1024 every row starts on its own cache line.

### Notes for the report

- The test machine (AMD Ryzen AI 9 HX 370) mixes fast cores (up to 5.2 GHz)
  and slower compact cores (up to 3.3 GHz). With `static`, every thread gets
  the same number of rows, so the slowest core decides the total time. With
  `dynamic`, faster cores take more rows. How much this matters depends on
  which cores the OS picks: for the sharpen on landscape_1024, both schedules
  reached about 8× with 8 threads.
- The CPU uses the `powersave` frequency governor, so clock speed changes
  between runs. That's why the range is wide and the median matters.
- Nearest neighbor does almost no math, so the work per pixel is tiny.
  Shrinking portrait_512 to 0.5× takes only 0.12 ms sequentially, so thread
  start-up overhead shows clearly: static stopped improving after 4 threads
  (3.9× with 8), and dynamic with 1 thread was slower than sequential
  (handing out rows one at a time has a cost). Enlarging landscape_1024 to
  2.0× (7.6 ms) scaled well, to about 8× with 8 threads.
- The GPU is an NVIDIA RTX 5070 Laptop GPU. The kernels themselves are very
  fast (sharpen 512×512: about 0.014 ms, 250× faster than the CPU), but after
  each copy the GPU often sits idle for about 1.1 or 2.3 ms before starting
  the next kernel. We confirmed this with `nsys`: the kernel runs for about
  0.005 ms and the gap is the GPU waiting (laptop power management). That's
  why kernel-only and with-transfers times are measured in separate loops,
  and why with-transfers speedups are small or even below 1× for the 512
  images.
- 16×16 blocks were faster than (or equal to) 32×32 for the kernel-only time
  in every case of the full run.
- In the full run, the GPU with transfers was **slower** than the CPU for
  shrinking with nearest neighbor (0.03×–0.24×): the work is tiny (under
  0.5 ms on the CPU), so the copies and the idle wait cost far more than they
  save. The GPU only wins with transfers when there is enough work, for
  example the sharpen on 1024 images (about 4×).
- Each program measures its own sequential baseline, and the OpenMP programs
  (built with `gcc`) and the CUDA programs (host code built by `nvcc` with
  `g++`) don't get exactly the same CPU times. For example, the sequential
  sharpen on landscape_1024 took 10.9 ms in the OpenMP program and 6.5 ms in
  the CUDA program. Speedups should be compared within one program.
- The full run was done in `powersave` mode, and some results are clearly
  noisy (for example OpenMP static with 8 threads on nearest 2.0×
  landscape_1024: 3.5×, while dynamic reached 7.2×). Running again in
  `performance` mode should make the numbers steadier.

### CUDA

- One GPU thread per output pixel, in 2D blocks of 16×16 and 32×32.
- Each thread checks `if (x >= w || y >= h) return;` because the grid can be
  slightly larger than the image.
- Timing with `cudaEvent`, measured two ways (the spec asks for both), each in
  its own loop:
  - **with transfers**: copy to GPU + kernel + copy back
  - **kernel only**: just the kernel, with the input already on the GPU
- The per-pixel function is `__host__ __device__`, so the CPU baseline and the
  GPU kernel run the same code.

---

## 5. What we measure

| Thing           | Values                                                    |
|-----------------|-----------------------------------------------------------|
| Images          | portrait_512, landscape_512, portrait_1024, landscape_1024 |
| Operations      | sharpen, resize 0.5×, resize 2.0×                         |
| OpenMP          | threads 1, 2, 4, 8 × schedule static, dynamic             |
| CUDA            | block 16×16, 32×32                                        |

Rules from the spec:

- 1 untimed warm-up run, then 5 timed runs. Report the **median** and the
  **range** (min–max).
- Don't time loading or saving the image.
- Speedup = sequential time ÷ parallel time.

---

## 6. Milestones (Nov 25 – Dec 3)

| #  | Date            | Milestone                  | Done when                                                                 |
|----|-----------------|----------------------------|---------------------------------------------------------------------------|
| M0 ✅ | **Nov 25**   | Planning                   | README and ROADMAP written. Filter, scaling and parallel methods chosen. Test images ready. |
| M1 ✅ | **Nov 26**   | Setup + sequential sharpen | `stb/` headers added. `openmp/laplacian_sharpen.c` loads an image, runs the sequential sharpen, times it, and saves the result. |
| M2 ✅ | **Nov 27**   | OpenMP sharpen             | OpenMP sharpen added to the same file. 1/2/4/8 threads × static/dynamic. Output matches the sequential version. |
| M3 ✅ | **Nov 28**   | Nearest neighbor (sequential + OpenMP) | `openmp/nearest_neighbor.c` works for 0.5× and 2.0×, same timing and output check. |
| M4 ✅ | **Nov 29 – 30** | CUDA                    | `cuda/laplacian_sharpen.cu` and `cuda/nearest_neighbor.cu` with 16×16 and 32×32 blocks, kernel-only and with-transfer times. |
| M5 ✅ | **Dec 1**    | Run all benchmarks         | Every program run on all 4 images. Output saved in `results/`. Tables and charts made for the report. |
| M6 ✅ | **Dec 2**    | Report                     | Report in `docs/report/` (Word): cover page and 8 pages with concept diagrams, results tables and charts, and analysis (scheduling on a hybrid CPU, thread overhead on small images, cache effects, GPU block size and copy cost). |
| M7 | **Dec 3**       | Presentation               | Demo works on new images outside the test set. README brought up to date. |

---

## 7. Grading checklist (from the spec)

- [ ] **Correctness (20):** no clipping. Sharpen and resize each work on their own. Parallel output matches sequential.
- [ ] **Code quality (25):** clean OpenMP and CUDA code. No race conditions, deadlocks or false sharing.
- [ ] **Benchmarking (20):** timing excludes loading and saving. 1 warm-up + 5 runs. Median and range. CUDA kernel time separate from copy time.
- [ ] **Report (20):** 4–6 pages.
- [ ] **Demo (15):** runs on images outside the test set.
