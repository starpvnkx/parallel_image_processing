# Roadmap

This document covers how the project is organized, what we chose to build,
and the milestones (simulated schedule: **Nov 25 – Dec 3**).

The requirements come from [docs/final_project_specification.pdf](docs/final_project_specification.pdf).

---

## 1. What we chose

The spec asks for exactly one filter, one scaling operation, and two parallel
methods.

| Choice          | What we use                 |
|-----------------|-----------------------------|
| Filter          | 3×3 Laplacian sharpen       |
| Scaling         | Bilinear interpolation      |
| Parallel method | OpenMP (CPU threads)        |
| Parallel method | CUDA (GPU)                  |

We keep it simple: plain C, one file per program, one compile command each,
no Makefile, no extra libraries besides `stb_image`.

---

## 2. Project structure

```
parallel_image_processing/
├── README.md
├── ROADMAP.md
├── docs/
│   └── final_project_specification.pdf
├── images/                 # test images (portrait/landscape, 512 and 1024) + SOURCES.md
├── stb/
│   ├── stb_image.h         # loads PNG/JPG
│   └── stb_image_write.h   # saves PNG
├── openmp/
│   ├── laplacian_sharpen.c # sequential + OpenMP sharpen, timing, output check
│   └── bilinear.c          # sequential + OpenMP resize, timing, output check
├── cuda/
│   ├── gaussian_blur.cu    # sequential + CUDA blur, timing, output check
│   └── bilinear.cu         # sequential + CUDA resize, timing, output check
└── results/                # copied program output, used for the report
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

### Bilinear interpolation

For a scale factor `s` (0.5 or 2.0), the output is `round(w × s)` ×
`round(h × s)`. For each output pixel `(x, y)`:

```
src_x = (x + 0.5) / s - 0.5        // where this pixel lands in the input
src_y = (y + 0.5) / s - 0.5
clamp src_x to [0, w-1] and src_y to [0, h-1]   // edge pixels outside the image

x0 = floor(src_x), x1 = min(x0 + 1, w - 1), fx = src_x - x0
y0 = floor(src_y), y1 = min(y0 + 1, h - 1), fy = src_y - y0

top    = in[y0][x0] * (1 - fx) + in[y0][x1] * fx
bottom = in[y1][x0] * (1 - fx) + in[y1][x1] * fx
out[y][x] = round(top * (1 - fy) + bottom * fy)
```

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
- Bilinear 0.5× scaled almost perfectly in our first run (7.7× with 8
  threads), because the output is small (256×256) and the work is mostly
  math. Bilinear 2.0× on the 1024 image scaled much worse (3.8× static, 5.2×
  dynamic) because it writes a 4 MB output (2048×2048), so memory speed
  becomes the limit.
- The GPU is an NVIDIA RTX 5070 Laptop GPU. The kernels themselves are very
  fast (blur 512×512: about 0.014 ms, 120× faster than the CPU), but after
  each copy the GPU often sits idle for about 1.1 or 2.3 ms before starting
  the next kernel. We confirmed this with `nsys`: the kernel runs for about
  0.005 ms and the gap is the GPU waiting (laptop power management). That's
  why kernel-only and with-transfers times are measured in separate loops,
  and why with-transfers speedups are small or even below 1× for the 512
  images.
- 16×16 blocks were faster than 32×32 for the kernel-only time in our first
  runs.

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
| M3 ✅ | **Nov 28**   | Bilinear (sequential + OpenMP) | `openmp/bilinear.c` works for 0.5× and 2.0×, same timing and output check. |
| M4 ✅ | **Nov 29 – 30** | CUDA                    | `cuda/gaussian_blur.cu` and `cuda/bilinear.cu` with 16×16 and 32×32 blocks, kernel-only and with-transfer times. |
| M5 | **Dec 1**       | Run all benchmarks         | Every program run on all 4 images. Output saved in `results/`. Tables and charts made for the report. |
| M6 | **Dec 2**       | Report                     | 4–6 page report: results, speedup, and why (thread overhead on small images, cache effects, GPU copy cost). |
| M7 | **Dec 3**       | Presentation               | Demo works on new images outside the test set. README brought up to date. |

---

## 7. Grading checklist (from the spec)

- [ ] **Correctness (20):** no clipping. Sharpen and resize each work on their own. Parallel output matches sequential.
- [ ] **Code quality (25):** clean OpenMP and CUDA code. No race conditions, deadlocks or false sharing.
- [ ] **Benchmarking (20):** timing excludes loading and saving. 1 warm-up + 5 runs. Median and range. CUDA kernel time separate from copy time.
- [ ] **Report (20):** 4–6 pages.
- [ ] **Demo (15):** runs on images outside the test set.
