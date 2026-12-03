# Parallel Image Processing

Final project for **CDA 4125: Concepts of Parallel and Distributed Processing**.

We take two simple image operations, a **Laplacian sharpen** and a
**nearest-neighbor resize**, and write each one three ways:

1. **Sequential**: a normal C loop with one thread (the baseline).
2. **OpenMP**: the same loop split across CPU threads.
3. **CUDA**: one GPU thread per output pixel.

Then we time all of them and compare how much faster the parallel versions are.

> **Status:** M6 done. All four programs work, the full benchmark has been run
> ([results/summary.md](results/summary.md), [results/charts/](results/charts/)),
> and the final report is in [docs/report/](docs/report/). The class
> presentation comes next (M7).

## Documentation

| Document | What's in it |
|----------|--------------|
| [docs/report/CDA4125_Final_Report_Herrera_Zeledon.docx](docs/report/CDA4125_Final_Report_Herrera_Zeledon.docx) | The final technical report |
| [docs/presentation/CDA4125_Presentation_Herrera_Zeledon.pptx](docs/presentation/CDA4125_Presentation_Herrera_Zeledon.pptx) | Class presentation (12 slides with speaker notes); also in Google Slides |
| [docs/RUNNING.md](docs/RUNNING.md) | How to compile and run each program, and how to run the full benchmark |
| [docs/ROADMAP.md](docs/ROADMAP.md) | Project structure, how the operations and parallel versions work, milestones, notes for the report |
| [docs/IMAGE_SOURCES.md](docs/IMAGE_SOURCES.md) | Where the test images come from |
| [docs/final_project_specification.pdf](docs/final_project_specification.pdf) | The assignment |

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

## Quick start

Run one program (OpenMP sharpen on a test image):

```bash
cd openmp && gcc -O2 -fopenmp laplacian_sharpen.c -o laplacian_sharpen -lm && ./laplacian_sharpen ../images/portrait_512.png
```

Run the full benchmark, then build the tables, from the project folder:

```bash
./run_benchmarks.sh && python3 summarize_results.py
```

All the details, including the CUDA programs, the charts and
troubleshooting, are in [docs/RUNNING.md](docs/RUNNING.md).

## Project layout

```
README.md              this file
docs/                  documentation and the assignment
images/                test images (portrait/landscape at 512 and 1024)
stb/                   image loading/saving libraries
openmp/                OpenMP programs (one .c file each)
cuda/                  CUDA programs (one .cu file each)
run_benchmarks.sh      runs every program on every test image
summarize_results.py   results → tables (results/summary.md)
make_charts.py         results → charts (results/charts/)
results/               benchmark output, tables and charts
```
