/*
 * 3x3 Laplacian sharpen on a grayscale image: sequential vs OpenMP.
 *
 * Kernel (center 5, cross -1):
 *      0 -1  0
 *     -1  5 -1
 *      0 -1  0
 *
 * Rules from the spec:
 *   - Pixels outside the image count as 0 (zero-padding).
 *   - No renormalization of the weights at the borders.
 *   - The output has the same size as the input.
 *
 * The result can go below 0 or above 255, so it is limited to 0..255
 * (saturation), because a pixel can only store values in that range.
 *
 * The OpenMP version is tested with 1, 2, 4 and 8 threads, using both
 * static and dynamic scheduling, and its output is compared with the
 * sequential output.
 *
 * Build:  gcc -O2 -fopenmp laplacian_sharpen.c -o laplacian_sharpen -lm
 * Run:    ./laplacian_sharpen ../images/portrait_512.png [output.png]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

#define STB_IMAGE_IMPLEMENTATION
#include "../stb/stb_image.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "../stb/stb_image_write.h"

#define WARMUP_RUNS 1
#define TIMED_RUNS 5
#define CACHE_LINE 64

static const int KERNEL[3][3] = {
    { 0, -1,  0},
    {-1,  5, -1},
    { 0, -1,  0},
};

static const int THREAD_COUNTS[] = {1, 2, 4, 8};
#define NUM_THREAD_COUNTS (int)(sizeof(THREAD_COUNTS) / sizeof(THREAD_COUNTS[0]))

// -----------------------------------------------------------------------------
// One output pixel. Both versions use this, so they compute exactly the same thing.
// -----------------------------------------------------------------------------
static inline unsigned char sharpen_pixel(const unsigned char *in, int width, int height,
                                          int x, int y)
{
    int sum = 0;

    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            int nx = x + dx;
            int ny = y + dy;

            // Zero-padding: a neighbor outside the image adds 0.
            if (nx < 0 || nx >= width || ny < 0 || ny >= height)
                continue;

            sum += KERNEL[dy + 1][dx + 1] * in[ny * width + nx];
        }
    }

    // Saturate: the sum can be from -4 * 255 to 5 * 255, but a pixel holds 0..255.
    if (sum < 0) sum = 0;
    if (sum > 255) sum = 255;
    return (unsigned char)sum;
}

// -----------------------------------------------------------------------------
// 1. Sequential Laplacian sharpen (baseline)
// -----------------------------------------------------------------------------
void laplacian_sharpen_sequential(const unsigned char *in, unsigned char *out,
                                  int width, int height)
{
    for (int y = 0; y < height; y++)
        for (int x = 0; x < width; x++)
            out[y * width + x] = sharpen_pixel(in, width, height, x, y);
}

// -----------------------------------------------------------------------------
// 2. OpenMP Laplacian sharpen
//
// The rows (outer loop) are split among the threads. schedule(runtime) means
// the schedule (static or dynamic) is picked in main() with omp_set_schedule(),
// so one function covers both.
//
// No locks are needed: the input is only read, and every thread writes to
// different output pixels. x, y and sum are declared inside the loop, so each
// thread has its own copy.
// -----------------------------------------------------------------------------
void laplacian_sharpen_openmp(const unsigned char *in, unsigned char *out,
                              int width, int height)
{
    #pragma omp parallel for schedule(runtime)
    for (int y = 0; y < height; y++)
        for (int x = 0; x < width; x++)
            out[y * width + x] = sharpen_pixel(in, width, height, x, y);
}

// -----------------------------------------------------------------------------
// Helpers
// -----------------------------------------------------------------------------

// Allocates an image buffer that starts at the beginning of a cache line.
// When the width is a multiple of 64 (512 and 1024 are), every row then starts
// on its own cache line, so two threads never write to the same cache line
// (no false sharing).
unsigned char *alloc_image(int width, int height)
{
    size_t size = (size_t)width * height;
    size_t padded = (size + CACHE_LINE - 1) / CACHE_LINE * CACHE_LINE;
    return aligned_alloc(CACHE_LINE, padded);
}

typedef void (*filter_function)(const unsigned char *, unsigned char *, int, int);

// Runs the filter WARMUP_RUNS times without timing, then TIMED_RUNS times with
// timing. Each run time (in ms) is stored in times_ms.
void time_filter(filter_function filter, const unsigned char *in, unsigned char *out,
                 int width, int height, double *times_ms)
{
    for (int i = 0; i < WARMUP_RUNS; i++)
        filter(in, out, width, height);

    for (int i = 0; i < TIMED_RUNS; i++) {
        double t0 = omp_get_wtime();
        filter(in, out, width, height);
        double t1 = omp_get_wtime();
        times_ms[i] = (t1 - t0) * 1000.0;
    }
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

// Counts how many pixels are different between two images.
long count_differences(const unsigned char *a, const unsigned char *b, int width, int height)
{
    long diff = 0;
    for (long i = 0; i < (long)width * height; i++)
        if (a[i] != b[i])
            diff++;
    return diff;
}

// -----------------------------------------------------------------------------
// Main
// -----------------------------------------------------------------------------
int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <input image> [output.png]\n", argv[0]);
        return 1;
    }
    const char *input_path = argv[1];
    const char *output_path = (argc >= 3) ? argv[2] : "laplacian_sharpen_output.png";

    // Load the image as grayscale (1 channel). Not timed.
    int width, height, original_channels;
    unsigned char *in = stbi_load(input_path, &width, &height, &original_channels, 1);
    if (!in) {
        fprintf(stderr, "Error: could not load '%s'\n", input_path);
        return 1;
    }

    unsigned char *out_seq = alloc_image(width, height);
    unsigned char *out_par = alloc_image(width, height);
    if (!out_seq || !out_par) {
        fprintf(stderr, "Error: out of memory\n");
        stbi_image_free(in);
        free(out_seq);
        free(out_par);
        return 1;
    }

    printf("============================================================================\n");
    printf("Laplacian sharpen 3x3\n");
    printf("Image: %s (%d x %d, grayscale)\n", input_path, width, height);
    printf("CPU cores available: %d\n", omp_get_num_procs());
    printf("Runs: %d warm-up + %d timed (times are median and min - max)\n",
           WARMUP_RUNS, TIMED_RUNS);
    printf("============================================================================\n\n");

    printf("%-26s %11s %23s %9s %11s %8s\n",
           "Version", "Median (ms)", "Range (ms)", "Speedup", "Efficiency", "Output");

    double times_ms[TIMED_RUNS];
    double min, max;

    // --- Sequential ---
    time_filter(laplacian_sharpen_sequential, in, out_seq, width, height, times_ms);
    double seq_median = median_and_range(times_ms, TIMED_RUNS, &min, &max);
    printf("%-26s %11.3f %10.3f - %10.3f %8.2fx %10s %8s\n",
           "Sequential", seq_median, min, max, 1.0, "-", "-");

    // --- OpenMP: every schedule x thread count ---
    const omp_sched_t schedules[] = {omp_sched_static, omp_sched_dynamic};
    const char *schedule_names[] = {"static", "dynamic"};
    int all_match = 1;

    for (int s = 0; s < 2; s++) {
        // Chunk size 0 means "use the default": static gives each thread one
        // equal block of rows, dynamic hands out one row at a time.
        omp_set_schedule(schedules[s], 0);

        for (int t = 0; t < NUM_THREAD_COUNTS; t++) {
            int threads = THREAD_COUNTS[t];
            omp_set_num_threads(threads);

            memset(out_par, 0, (size_t)width * height);  // so the check is fair
            time_filter(laplacian_sharpen_openmp, in, out_par, width, height, times_ms);
            double median = median_and_range(times_ms, TIMED_RUNS, &min, &max);

            double speedup = seq_median / median;
            double efficiency = speedup / threads * 100.0;
            long diff = count_differences(out_seq, out_par, width, height);
            if (diff != 0)
                all_match = 0;

            char label[64];
            snprintf(label, sizeof(label), "OpenMP %-7s %d thread%s",
                     schedule_names[s], threads, threads == 1 ? "" : "s");
            printf("%-26s %11.3f %10.3f - %10.3f %8.2fx %9.1f%% %8s\n",
                   label, median, min, max, speedup, efficiency,
                   diff == 0 ? "match" : "DIFFERS");
        }
    }

    printf("\nOutput check: %s\n", all_match
           ? "every OpenMP output matches the sequential output"
           : "ERROR: some OpenMP outputs differ from the sequential output");

    // Save the result. Not timed.
    if (!stbi_write_png(output_path, width, height, 1, out_par, width)) {
        fprintf(stderr, "Error: could not save '%s'\n", output_path);
    } else {
        printf("Saved sharpened image to '%s'\n", output_path);
    }

    stbi_image_free(in);
    free(out_seq);
    free(out_par);
    return all_match ? 0 : 1;
}
