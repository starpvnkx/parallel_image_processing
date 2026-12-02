/*
 * Bilinear interpolation (resize) on a grayscale image: sequential (CPU) vs
 * CUDA (GPU).
 *
 * For every output pixel we find where it lands in the input image, then mix
 * the 4 nearest input pixels, weighted by how close they are.
 *
 * Rules from the spec:
 *   - Any scale factor works; we test 0.5 (shrink) and 2.0 (enlarge).
 *   - Positions that fall outside the input are clamped to the edge pixels.
 *
 * The CUDA version uses one GPU thread per output pixel, in 2D blocks of
 * 16x16 and 32x32 threads. For each block size we report two times:
 *   - kernel only:     just the GPU computation (input already on the GPU)
 *   - with transfers:  copy image to GPU + kernel + copy result back
 * They are measured in two separate loops. On some GPUs (for example laptop
 * GPUs with power management) the GPU waits about 1 ms after a copy before it
 * starts the next kernel. Timing the kernel in its own loop keeps that wait
 * out of the kernel-only time; the with-transfers time still includes it.
 *
 * Build:  nvcc -O2 -arch=native bilinear.cu -o bilinear
 * Run:    ./bilinear ../images/landscape_1024.png 2.0 [output.png]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

// nvcc warns about unused variables inside stb (warning 550); hide those
// warnings for the stb code only.
#pragma nv_diag_suppress 550
#define STB_IMAGE_IMPLEMENTATION
#include "../stb/stb_image.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "../stb/stb_image_write.h"
#pragma nv_diag_default 550

#define WARMUP_RUNS 1
#define TIMED_RUNS 5

static const int BLOCK_SIZES[] = {16, 32};
#define NUM_BLOCK_SIZES (int)(sizeof(BLOCK_SIZES) / sizeof(BLOCK_SIZES[0]))

// Stops the program with a message if a CUDA call fails.
#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err = (call);                                             \
        if (err != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,  \
                    cudaGetErrorString(err));                                 \
            exit(1);                                                          \
        }                                                                     \
    } while (0)

// -----------------------------------------------------------------------------
// One output pixel. __host__ __device__ means this function is compiled for
// both the CPU and the GPU, so both versions use the same formula.
// -----------------------------------------------------------------------------
__host__ __device__ inline unsigned char bilinear_pixel(const unsigned char *in, int in_width,
                                                        int in_height, int x, int y,
                                                        float factor)
{
    // Where the center of output pixel (x, y) lands in the input image.
    float src_x = (x + 0.5f) / factor - 0.5f;
    float src_y = (y + 0.5f) / factor - 0.5f;

    // Clamp to the image, so positions outside it use the edge pixels.
    if (src_x < 0) src_x = 0;
    if (src_y < 0) src_y = 0;
    if (src_x > in_width - 1) src_x = in_width - 1;
    if (src_y > in_height - 1) src_y = in_height - 1;

    // The 4 neighbors: (x0, y0) is the top-left one.
    // src_x and src_y are never negative here, so (int) works like floor().
    int x0 = (int)src_x;
    int y0 = (int)src_y;
    int x1 = (x0 + 1 < in_width) ? x0 + 1 : x0;
    int y1 = (y0 + 1 < in_height) ? y0 + 1 : y0;

    // How far we are from the top-left neighbor (0.0 to 1.0).
    float fx = src_x - x0;
    float fy = src_y - y0;

    float top_left     = in[y0 * in_width + x0];
    float top_right    = in[y0 * in_width + x1];
    float bottom_left  = in[y1 * in_width + x0];
    float bottom_right = in[y1 * in_width + x1];

    // Mix horizontally, then vertically.
    float top    = top_left    * (1 - fx) + top_right    * fx;
    float bottom = bottom_left * (1 - fx) + bottom_right * fx;
    float value  = top * (1 - fy) + bottom * fy;

    // The weights add up to 1, so value stays between 0 and 255 (no clipping).
    // Adding 0.5 rounds to the nearest integer.
    return (unsigned char)(value + 0.5f);
}

// -----------------------------------------------------------------------------
// 1. Sequential bilinear resize (CPU baseline)
// -----------------------------------------------------------------------------
void bilinear_sequential(const unsigned char *in, int in_width, int in_height,
                         unsigned char *out, int out_width, int out_height, float factor)
{
    for (int y = 0; y < out_height; y++)
        for (int x = 0; x < out_width; x++)
            out[y * out_width + x] = bilinear_pixel(in, in_width, in_height, x, y, factor);
}

// -----------------------------------------------------------------------------
// 2. CUDA bilinear kernel: each GPU thread computes one output pixel.
//
// The grid is rounded up to whole blocks, so it can be a bit larger than the
// output image. Threads that land outside it do nothing (boundary masking).
// in and out are in the GPU's global memory.
// -----------------------------------------------------------------------------
__global__ void bilinear_kernel(const unsigned char *in, int in_width, int in_height,
                                unsigned char *out, int out_width, int out_height,
                                float factor)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= out_width || y >= out_height)
        return;

    out[y * out_width + x] = bilinear_pixel(in, in_width, in_height, x, y, factor);
}

// -----------------------------------------------------------------------------
// Helpers
// -----------------------------------------------------------------------------
double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

static int compare_doubles(const void *a, const void *b)
{
    double x = *(const double *)a;
    double y = *(const double *)b;
    return (x > y) - (x < y);
}

// Sorts the times and returns the median. min and max are the range.
double median_and_range(double *times_ms, int n, double *min, double *max)
{
    qsort(times_ms, n, sizeof(double), compare_doubles);
    *min = times_ms[0];
    *max = times_ms[n - 1];
    return times_ms[n / 2];  // n is odd (5), so this is the middle value
}

// Counts how many pixels are different between two images, and stores the
// biggest difference in *max_diff.
long count_differences(const unsigned char *a, const unsigned char *b, int width, int height,
                       int *max_diff)
{
    long diff = 0;
    *max_diff = 0;
    for (long i = 0; i < (long)width * height; i++) {
        int d = abs(a[i] - b[i]);
        if (d != 0)
            diff++;
        if (d > *max_diff)
            *max_diff = d;
    }
    return diff;
}

// -----------------------------------------------------------------------------
// Main
// -----------------------------------------------------------------------------
int main(int argc, char **argv)
{
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <input image> <scale factor> [output.png]\n", argv[0]);
        fprintf(stderr, "Example: %s ../images/landscape_1024.png 0.5\n", argv[0]);
        return 1;
    }
    const char *input_path = argv[1];
    float factor = (float)atof(argv[2]);
    const char *output_path = (argc >= 4) ? argv[3] : "bilinear_output.png";

    if (factor <= 0) {
        fprintf(stderr, "Error: the scale factor must be a positive number\n");
        return 1;
    }

    int gpu_count = 0;
    if (cudaGetDeviceCount(&gpu_count) != cudaSuccess || gpu_count == 0) {
        fprintf(stderr, "Error: no CUDA-capable GPU found\n");
        return 1;
    }
    cudaDeviceProp gpu;
    CUDA_CHECK(cudaGetDeviceProperties(&gpu, 0));

    // Load the image as grayscale (1 channel). Not timed.
    int in_width, in_height, original_channels;
    unsigned char *in = stbi_load(input_path, &in_width, &in_height, &original_channels, 1);
    if (!in) {
        fprintf(stderr, "Error: could not load '%s'\n", input_path);
        return 1;
    }

    // Output size: input size times the factor, rounded, at least 1 pixel.
    int out_width = (int)(in_width * factor + 0.5f);
    int out_height = (int)(in_height * factor + 0.5f);
    if (out_width < 1) out_width = 1;
    if (out_height < 1) out_height = 1;

    size_t in_bytes = (size_t)in_width * in_height;
    size_t out_bytes = (size_t)out_width * out_height;
    unsigned char *out_seq = (unsigned char *)malloc(out_bytes);
    unsigned char *out_gpu = (unsigned char *)malloc(out_bytes);
    if (!out_seq || !out_gpu) {
        fprintf(stderr, "Error: out of memory\n");
        return 1;
    }

    // GPU buffers are allocated once, outside the timed region.
    unsigned char *d_in, *d_out;
    CUDA_CHECK(cudaMalloc(&d_in, in_bytes));
    CUDA_CHECK(cudaMalloc(&d_out, out_bytes));

    // CUDA events measure time on the GPU itself.
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    printf("====================================================================================\n");
    printf("Bilinear interpolation, scale %.2fx\n", factor);
    printf("Image: %s (%d x %d -> %d x %d, grayscale)\n",
           input_path, in_width, in_height, out_width, out_height);
    printf("GPU: %s\n", gpu.name);
    printf("Runs: %d warm-up + %d timed (times are median and min - max)\n",
           WARMUP_RUNS, TIMED_RUNS);
    printf("====================================================================================\n\n");

    double times_ms[TIMED_RUNS];
    double min, max;

    // --- Sequential (CPU) ---
    for (int i = 0; i < WARMUP_RUNS; i++)
        bilinear_sequential(in, in_width, in_height, out_seq, out_width, out_height, factor);

    for (int i = 0; i < TIMED_RUNS; i++) {
        double t0 = now_ms();
        bilinear_sequential(in, in_width, in_height, out_seq, out_width, out_height, factor);
        times_ms[i] = now_ms() - t0;
    }
    double seq_median = median_and_range(times_ms, TIMED_RUNS, &min, &max);
    printf("Sequential (CPU): median %.3f ms   range %.3f - %.3f ms\n\n", seq_median, min, max);

    // --- CUDA: every block size ---
    printf("%-12s %-16s %11s %23s %9s %8s\n",
           "Block", "Time", "Median (ms)", "Range (ms)", "Speedup", "Output");
    int all_match = 1;

    for (int b = 0; b < NUM_BLOCK_SIZES; b++) {
        int block_size = BLOCK_SIZES[b];
        dim3 block(block_size, block_size);
        dim3 grid((out_width + block_size - 1) / block_size,
                  (out_height + block_size - 1) / block_size);

        double kernel_ms[TIMED_RUNS];
        double total_ms[TIMED_RUNS];
        memset(out_gpu, 0, out_bytes);  // so the check is fair

        // Loop 1, with transfers: copy in + kernel + copy out.
        // The warm-up run also absorbs one-time GPU startup costs.
        for (int i = 0; i < WARMUP_RUNS + TIMED_RUNS; i++) {
            CUDA_CHECK(cudaEventRecord(start));
            CUDA_CHECK(cudaMemcpy(d_in, in, in_bytes, cudaMemcpyHostToDevice));
            bilinear_kernel<<<grid, block>>>(d_in, in_width, in_height,
                                             d_out, out_width, out_height, factor);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy(out_gpu, d_out, out_bytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaEventRecord(stop));
            CUDA_CHECK(cudaEventSynchronize(stop));

            float ms;
            CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
            if (i >= WARMUP_RUNS)
                total_ms[i - WARMUP_RUNS] = ms;
        }

        // Loop 2, kernel only: the input is already on the GPU from loop 1.
        for (int i = 0; i < WARMUP_RUNS + TIMED_RUNS; i++) {
            CUDA_CHECK(cudaEventRecord(start));
            bilinear_kernel<<<grid, block>>>(d_in, in_width, in_height,
                                             d_out, out_width, out_height, factor);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaEventRecord(stop));
            CUDA_CHECK(cudaEventSynchronize(stop));

            float ms;
            CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
            if (i >= WARMUP_RUNS)
                kernel_ms[i - WARMUP_RUNS] = ms;
        }

        int max_diff;
        long diff = count_differences(out_seq, out_gpu, out_width, out_height, &max_diff);
        if (diff != 0)
            all_match = 0;

        char label[16];
        snprintf(label, sizeof(label), "%dx%d", block_size, block_size);

        double median = median_and_range(kernel_ms, TIMED_RUNS, &min, &max);
        printf("%-12s %-16s %11.3f %10.3f - %10.3f %8.2fx %8s\n", label, "kernel only",
               median, min, max, seq_median / median, diff == 0 ? "match" : "DIFFERS");

        median = median_and_range(total_ms, TIMED_RUNS, &min, &max);
        printf("%-12s %-16s %11.3f %10.3f - %10.3f %8.2fx\n", "", "with transfers",
               median, min, max, seq_median / median);

        if (diff != 0)
            printf("%-12s %ld pixels differ, by at most %d\n", "", diff, max_diff);
    }

    printf("\nOutput check: %s\n", all_match
           ? "every CUDA output matches the sequential output"
           : "ERROR: some CUDA outputs differ from the sequential output");

    // Save the result. Not timed.
    if (!stbi_write_png(output_path, out_width, out_height, 1, out_gpu, out_width)) {
        fprintf(stderr, "Error: could not save '%s'\n", output_path);
    } else {
        printf("Saved resized image to '%s'\n", output_path);
    }

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
    stbi_image_free(in);
    free(out_seq);
    free(out_gpu);
    return all_match ? 0 : 1;
}
