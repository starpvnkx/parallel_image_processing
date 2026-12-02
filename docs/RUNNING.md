# Running the project

How to compile and run each program on its own, and how to run the full
benchmark. All commands are for Linux and start from the project folder
(the folder that contains `README.md`) unless the step says otherwise.

---

## 1. Requirements

| What | Needed for | Check it with |
|------|------------|---------------|
| `gcc` with OpenMP | the OpenMP programs | `gcc --version` |
| NVIDIA GPU + CUDA Toolkit (`nvcc`) | the CUDA programs | `nvidia-smi` and `nvcc --version` |
| Python 3 | `summarize_results.py` | `python3 --version` |
| `matplotlib` (in `.venv`) | `make_charts.py` | see [step 4.4](#44-draw-the-charts) |

The image libraries (`stb/stb_image.h` and `stb/stb_image_write.h`) are
already in the repository. Nothing else needs to be installed.

---

## 2. What every program does

There are four programs, one file each:

| File | Operation | Parallel method |
|------|-----------|-----------------|
| `openmp/laplacian_sharpen.c` | Laplacian sharpen | OpenMP (CPU threads) |
| `openmp/nearest_neighbor.c` | Nearest-neighbor resize | OpenMP (CPU threads) |
| `cuda/laplacian_sharpen.cu` | Laplacian sharpen | CUDA (GPU) |
| `cuda/nearest_neighbor.cu` | Nearest-neighbor resize | CUDA (GPU) |

Every program:

1. Loads the input image and converts it to grayscale (any PNG, JPG or BMP
   works, of any size).
2. Times the sequential version and the parallel version: 1 warm-up run, then
   5 timed runs each. Loading and saving are not timed.
3. Prints a table with the **median** time, the **range** (min – max) and the
   **speedup** compared with the sequential version.
4. Checks that the parallel output is exactly the same as the sequential
   output, and prints `match` or `DIFFERS`.
5. Saves the result image.

The exit code is `0` when every output matches, and `1` when something went
wrong (bad arguments, missing file, or an output that differs).

| Program | Configurations it tests |
|---------|-------------------------|
| OpenMP | 1, 2, 4 and 8 threads × `static` and `dynamic` scheduling |
| CUDA | 16×16 and 32×32 thread blocks, each timed **kernel only** and **with transfers** (copy to GPU + kernel + copy back) |

---

## 3. Run each program on its own

### 3.1 OpenMP: Laplacian sharpen

```bash
cd openmp
```

```bash
gcc -O2 -fopenmp laplacian_sharpen.c -o laplacian_sharpen -lm
```

```bash
./laplacian_sharpen ../images/portrait_512.png sharpened.png
```

Arguments: `./laplacian_sharpen <input image> [output.png]`

- `<input image>`: the image to sharpen.
- `[output.png]` (optional): where to save the result. Default:
  `laplacian_sharpen_output.png`.

### 3.2 OpenMP: nearest-neighbor resize

```bash
cd openmp
```

```bash
gcc -O2 -fopenmp nearest_neighbor.c -o nearest_neighbor -lm
```

Shrink to half size:

```bash
./nearest_neighbor ../images/landscape_1024.png 0.5 half.png
```

Enlarge to double size:

```bash
./nearest_neighbor ../images/landscape_1024.png 2.0 double.png
```

Arguments: `./nearest_neighbor <input image> <scale factor> [output.png]`

- `<scale factor>`: any positive number. The output size is the input size
  times the factor, rounded (1024 × 0.5 = 512, 1024 × 2.0 = 2048).
- `[output.png]` (optional): default `nearest_neighbor_output.png`.

### 3.3 CUDA: Laplacian sharpen

```bash
cd cuda
```

```bash
nvcc -O2 -arch=native laplacian_sharpen.cu -o laplacian_sharpen
```

```bash
./laplacian_sharpen ../images/portrait_512.png sharpened.png
```

Same arguments as the OpenMP version ([3.1](#31-openmp-laplacian-sharpen)).

### 3.4 CUDA: nearest-neighbor resize

```bash
cd cuda
```

```bash
nvcc -O2 -arch=native nearest_neighbor.cu -o nearest_neighbor
```

```bash
./nearest_neighbor ../images/landscape_1024.png 2.0 double.png
```

Same arguments as the OpenMP version ([3.2](#32-openmp-nearest-neighbor-resize)).

### 3.5 Using your own images

Any image works, which is useful for the class demo. For example, from the
`openmp` folder:

```bash
./laplacian_sharpen ~/Pictures/my_photo.jpg my_photo_sharpened.png
```

Color images are converted to grayscale first, because the spec only covers
single-channel images.

### 3.6 Test images

| File | Size |
|------|------|
| `images/portrait_512.png` | 512 × 512 |
| `images/landscape_512.png` | 512 × 512 |
| `images/portrait_1024.png` | 1024 × 1024 |
| `images/landscape_1024.png` | 1024 × 1024 |

Their sources are listed in [IMAGE_SOURCES.md](IMAGE_SOURCES.md).

---

## 4. Run the full benchmark

### 4.1 (Recommended) Steady CPU speed

Laptops change CPU speed all the time to save power, which makes timings
jump around. Before benchmarking, switch to `performance` mode:

```bash
sudo cpupower frequency-set -g performance
```

Check that it changed:

```bash
cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor
```

When you're done, you can switch back with
`sudo cpupower frequency-set -g powersave`.

### 4.2 Run every program on every image

```bash
./run_benchmarks.sh
```

This takes about 30 seconds. It:

1. Compiles the four programs with the commands from section 3.
2. Saves the machine details (CPU, GPU, CPU mode, compiler versions) to
   `results/system.txt`.
3. Runs the sharpen on the 4 test images, and nearest neighbor at 0.5× and
   2.0× on the 4 test images, for both OpenMP and CUDA (24 runs).
4. Saves each program's output to `results/<method>_<operation>_<image>.txt`,
   for example `results/openmp_sharpen_portrait_512.txt`.
5. Saves the output images to `results/images/` (not committed to git).

It stops at the first error, so if it prints `Done.` at the end, every output
check passed.

### 4.3 Make the tables

```bash
python3 summarize_results.py
```

This reads the 24 output files and writes `results/summary.md`: one table per
operation and method, with median, range and speedup in every cell.

### 4.4 Draw the charts

The first time only, create a virtual environment and install `matplotlib`
in it:

```bash
python3 -m venv .venv
```

```bash
.venv/bin/pip install matplotlib
```

Then draw the charts:

```bash
.venv/bin/python make_charts.py
```

This writes three charts to `results/charts/`:

| Chart | Shows |
|-------|-------|
| `openmp_speedup.png` | OpenMP speedup vs threads, static vs dynamic, 512 vs 1024 |
| `cuda_speedup.png` | CUDA speedup, kernel only vs with transfers (16×16 blocks) |
| `cuda_block_size.png` | CUDA kernel time, 16×16 vs 32×32 blocks |

### 4.5 Everything in one go

```bash
./run_benchmarks.sh && python3 summarize_results.py && .venv/bin/python make_charts.py
```

---

## 5. Troubleshooting

| Problem | What to do |
|---------|------------|
| `Error: no CUDA-capable GPU found` | The machine has no NVIDIA GPU, or its driver isn't loaded. Check with `nvidia-smi`. The OpenMP programs still work. |
| `nvcc fatal: ... -arch=native` | `-arch=native` needs a GPU in the machine you compile on. Replace it with your GPU's architecture, for example `-arch=sm_86`. |
| `Error: could not load '...'` | Check the image path. Paths are relative to the folder you run the program from (from `openmp/` or `cuda/`, the test images are in `../images/`). |
| `ModuleNotFoundError: No module named 'matplotlib'` | Run `make_charts.py` with `.venv/bin/python`, not `python3`, and do the setup in [4.4](#44-draw-the-charts) first. |
| `python3 -m venv` fails | Install the venv package: `sudo apt install python3-venv`. |
| A table says `DIFFERS` | The parallel output doesn't match the sequential one. The program exits with code 1, and `run_benchmarks.sh` stops. This shouldn't happen; report it as a bug. |
| Timings change a lot between runs | Use `performance` mode ([4.1](#41-recommended-steady-cpu-speed)) and close other programs. |
