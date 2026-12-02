# Parallel Image Processing

Final project for **CDA 4125: Concepts of Parallel and Distributed Processing**.

We take two simple image operations, a **Laplacian sharpen** and a
**nearest-neighbor resize**, and write each one three ways:

1. **Sequential**: a normal C loop with one thread (the baseline).
2. **OpenMP**: the same loop split across CPU threads.
3. **CUDA**: one GPU thread per output pixel.

Then we time all of them and compare how much faster the parallel versions are.

The full assignment is in [docs/final_project_specification.pdf](docs/final_project_specification.pdf).
The plan and milestones are in [ROADMAP.md](ROADMAP.md).

> **Status:** M4 done. All four programs work: OpenMP and CUDA versions of
> the Laplacian sharpen and the nearest-neighbor resize, each compared with
> the sequential version.
> Running the full benchmark comes next (M5).

---

## The two operations

**Laplacian sharpen (3×3).** Each output pixel is 5 times itself minus its
4 direct neighbors (up, down, left, right):

```
 0 -1  0
-1  5 -1
 0 -1  0
```

This makes edges stand out more. Pixels outside the image count as `0`
(zero-padding), and the weights are never changed at the borders. The result
is limited to 0..255, because a pixel can't store anything else. The output
image is the same size as the input.

**Nearest-neighbor resampling (resize).** For each output pixel, we find the
matching spot in the input image and copy the input pixel at that spot. We
test shrinking to **0.5×** and enlarging to **2.0×**. Spots that fall outside
the image use the closest edge pixel.

## How each program works

Each program is a single file that:

1. Loads an image as grayscale (with `stb_image.h`).
2. Runs the sequential version and the parallel version: 1 warm-up run, then
   5 timed runs each.
3. Prints the **median** time and the **range** (min–max), plus the speedup.
4. Checks that the parallel output matches the sequential output.
5. Saves the result image so we can look at it.

Loading and saving are not timed. Only the operation itself is.

## Build and run (planned)

OpenMP, Laplacian sharpen:

```bash
cd openmp
```

```bash
gcc -O2 -fopenmp laplacian_sharpen.c -o laplacian_sharpen -lm
```

```bash
./laplacian_sharpen ../images/portrait_512.png
```

OpenMP, nearest neighbor (second argument is the scale factor):

```bash
gcc -O2 -fopenmp nearest_neighbor.c -o nearest_neighbor -lm
```

```bash
./nearest_neighbor ../images/landscape_1024.png 2.0
```

CUDA works the same way, but with `nvcc` from the `cuda/` folder
(`-arch=native` compiles for the GPU in your machine):

```bash
cd cuda
```

```bash
nvcc -O2 -arch=native laplacian_sharpen.cu -o laplacian_sharpen
```

```bash
./laplacian_sharpen ../images/portrait_512.png
```

```bash
nvcc -O2 -arch=native nearest_neighbor.cu -o nearest_neighbor
```

```bash
./nearest_neighbor ../images/landscape_1024.png 2.0
```

## Requirements

- Linux with `gcc` (OpenMP is included)
- An NVIDIA GPU and the CUDA Toolkit (`nvcc`) for the CUDA part
- `stb_image.h` and `stb_image_write.h`, single-header image libraries
  included in the repository

## Test images

The spec asks for a portrait photo and a landscape photo, each at 512×512 and
1024×1024. They are in [images/](images/), and their sources are listed in
[images/SOURCES.md](images/SOURCES.md).
