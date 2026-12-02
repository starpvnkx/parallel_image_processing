/*
 * Bilinear interpolation (resize) on a grayscale image: sequential vs OpenMP.
 *
 * For every output pixel we find where it lands in the input image, then mix
 * the 4 nearest input pixels, weighted by how close they are.
 *
 * Rules from the spec:
 *   - Any scale factor works; we test 0.5 (shrink) and 2.0 (enlarge).
 *   - Positions that fall outside the input are clamped to the edge pixels.
 *
 * The OpenMP version is tested with 1, 2, 4 and 8 threads, using both
 * static and dynamic scheduling, and its output is compared with the
 * sequential output.
 *
 * Build:  gcc -O2 -fopenmp bilinear.c -o bilinear -lm
 * Run:    ./bilinear ../images/landscape_1024.png 2.0 [output.png]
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

static const int THREAD_COUNTS[] = {1, 2, 4, 8};
#define NUM_THREAD_COUNTS (int)(sizeof(THREAD_COUNTS) / sizeof(THREAD_COUNTS[0]))

// -----------------------------------------------------------------------------
// One output pixel. Both versions use this, so they compute exactly the same thing.
// -----------------------------------------------------------------------------
static inline unsigned char bilinear_pixel(const unsigned char *in, int in_width,
                                           int in_height, int x, int y, float factor)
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
// 1. Sequential bilinear resize (baseline)
// -----------------------------------------------------------------------------
void bilinear_sequential(const unsigned char *in, int in_width, int in_height,
                         unsigned char *out, int out_width, int out_height, float factor)
{
    for (int y = 0; y < out_height; y++)
        for (int x = 0; x < out_width; x++)
            out[y * out_width + x] = bilinear_pixel(in, in_width, in_height, x, y, factor);
}

// -----------------------------------------------------------------------------
// 2. OpenMP bilinear resize
//
// The output rows (outer loop) are split among the threads. schedule(runtime)
// means the schedule (static or dynamic) is picked in main() with
// omp_set_schedule(), so one function covers both.
//
// No locks are needed: the input is only read, and every thread writes to
// different output pixels.
// -----------------------------------------------------------------------------
void bilinear_openmp(const unsigned char *in, int in_width, int in_height,
                     unsigned char *out, int out_width, int out_height, float factor)
{
    #pragma omp parallel for schedule(runtime)
    for (int y = 0; y < out_height; y++)
        for (int x = 0; x < out_width; x++)
            out[y * out_width + x] = bilinear_pixel(in, in_width, in_height, x, y, factor);
}

// -----------------------------------------------------------------------------
// Helpers
// -----------------------------------------------------------------------------

// Allocates an image buffer that starts at the beginning of a cache line.
// When the width is a multiple of 64 (256, 512, 1024 and 2048 are), every row
// then starts on its own cache line, so two threads never write to the same
// cache line (no false sharing).
unsigned char *alloc_image(int width, int height)
{
    size_t size = (size_t)width * height;
    size_t padded = (size + CACHE_LINE - 1) / CACHE_LINE * CACHE_LINE;
    return aligned_alloc(CACHE_LINE, padded);
}

typedef void (*resize_function)(const unsigned char *, int, int,
                                unsigned char *, int, int, float);

// Runs the resize WARMUP_RUNS times without timing, then TIMED_RUNS times with
// timing. Each run time (in ms) is stored in times_ms.
void time_resize(resize_function resize, const unsigned char *in, int in_width, int in_height,
                 unsigned char *out, int out_width, int out_height, float factor,
                 double *times_ms)
{
    for (int i = 0; i < WARMUP_RUNS; i++)
        resize(in, in_width, in_height, out, out_width, out_height, factor);

    for (int i = 0; i < TIMED_RUNS; i++) {
        double t0 = omp_get_wtime();
        resize(in, in_width, in_height, out, out_width, out_height, factor);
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

    unsigned char *out_seq = alloc_image(out_width, out_height);
    unsigned char *out_par = alloc_image(out_width, out_height);
    if (!out_seq || !out_par) {
        fprintf(stderr, "Error: out of memory\n");
        stbi_image_free(in);
        free(out_seq);
        free(out_par);
        return 1;
    }

    printf("============================================================================\n");
    printf("Bilinear interpolation, scale %.2fx\n", factor);
    printf("Image: %s (%d x %d -> %d x %d, grayscale)\n",
           input_path, in_width, in_height, out_width, out_height);
    printf("CPU cores available: %d\n", omp_get_num_procs());
    printf("Runs: %d warm-up + %d timed (times are median and min - max)\n",
           WARMUP_RUNS, TIMED_RUNS);
    printf("============================================================================\n\n");

    printf("%-26s %11s %23s %9s %11s %8s\n",
           "Version", "Median (ms)", "Range (ms)", "Speedup", "Efficiency", "Output");

    double times_ms[TIMED_RUNS];
    double min, max;

    // --- Sequential ---
    time_resize(bilinear_sequential, in, in_width, in_height,
                out_seq, out_width, out_height, factor, times_ms);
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

            memset(out_par, 0, (size_t)out_width * out_height);  // so the check is fair
            time_resize(bilinear_openmp, in, in_width, in_height,
                        out_par, out_width, out_height, factor, times_ms);
            double median = median_and_range(times_ms, TIMED_RUNS, &min, &max);

            double speedup = seq_median / median;
            double efficiency = speedup / threads * 100.0;
            long diff = count_differences(out_seq, out_par, out_width, out_height);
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
    if (!stbi_write_png(output_path, out_width, out_height, 1, out_par, out_width)) {
        fprintf(stderr, "Error: could not save '%s'\n", output_path);
    } else {
        printf("Saved resized image to '%s'\n", output_path);
    }

    stbi_image_free(in);
    free(out_seq);
    free(out_par);
    return all_match ? 0 : 1;
}
