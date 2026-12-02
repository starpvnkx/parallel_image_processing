/*
 * 3x3 Gaussian blur on a grayscale image.
 *
 * Kernel (divided by 16):
 *     1 2 1
 *     2 4 2
 *     1 2 1
 *
 * Rules from the spec:
 *   - Pixels outside the image count as 0 (zero-padding).
 *   - Always divide by 16, also at the borders (no renormalization).
 *   - The output has the same size as the input.
 *
 * Build:  gcc -O2 -fopenmp gaussian_blur.c -o gaussian_blur -lm
 * Run:    ./gaussian_blur ../images/portrait_512.png [output.png]
 */
#include <stdio.h>
#include <stdlib.h>
#include <omp.h>

#define STB_IMAGE_IMPLEMENTATION
#include "../stb/stb_image.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "../stb/stb_image_write.h"

#define WARMUP_RUNS 1
#define TIMED_RUNS 5

static const int KERNEL[3][3] = {
    {1, 2, 1},
    {2, 4, 2},
    {1, 2, 1},
};

// -----------------------------------------------------------------------------
// 1. Sequential Gaussian blur (baseline)
// -----------------------------------------------------------------------------
void gaussian_blur_sequential(const unsigned char *in, unsigned char *out,
                              int width, int height)
{
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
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

            // Divide by 16, rounding to the nearest integer (+8 is half of 16).
            // The largest possible sum is 16 * 255, so the result is at most 255.
            out[y * width + x] = (unsigned char)((sum + 8) / 16);
        }
    }
}

// -----------------------------------------------------------------------------
// Timing helpers
// -----------------------------------------------------------------------------
static int compare_doubles(const void *a, const void *b)
{
    double x = *(const double *)a;
    double y = *(const double *)b;
    return (x > y) - (x < y);
}

// Sorts the times, prints the median and the range (min - max),
// and returns the median.
double print_times(const char *label, double *times_ms, int n)
{
    qsort(times_ms, n, sizeof(double), compare_doubles);
    double median = times_ms[n / 2];  // n is odd (5), so this is the middle value

    printf("%-28s median %9.3f ms   range %9.3f - %9.3f ms\n",
           label, median, times_ms[0], times_ms[n - 1]);
    return median;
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
    const char *output_path = (argc >= 3) ? argv[2] : "gaussian_blur_output.png";

    // Load the image as grayscale (1 channel). Not timed.
    int width, height, original_channels;
    unsigned char *in = stbi_load(input_path, &width, &height, &original_channels, 1);
    if (!in) {
        fprintf(stderr, "Error: could not load '%s'\n", input_path);
        return 1;
    }

    unsigned char *out_seq = malloc((size_t)width * height);
    if (!out_seq) {
        fprintf(stderr, "Error: out of memory\n");
        stbi_image_free(in);
        return 1;
    }

    printf("============================================================\n");
    printf("Gaussian blur 3x3\n");
    printf("Image: %s (%d x %d, grayscale)\n", input_path, width, height);
    printf("Runs: %d warm-up + %d timed\n", WARMUP_RUNS, TIMED_RUNS);
    printf("============================================================\n");

    // --- Sequential ---
    double times_ms[TIMED_RUNS];

    for (int i = 0; i < WARMUP_RUNS; i++)
        gaussian_blur_sequential(in, out_seq, width, height);

    for (int i = 0; i < TIMED_RUNS; i++) {
        double t0 = omp_get_wtime();
        gaussian_blur_sequential(in, out_seq, width, height);
        double t1 = omp_get_wtime();
        times_ms[i] = (t1 - t0) * 1000.0;
    }
    print_times("Sequential", times_ms, TIMED_RUNS);

    // Save the result. Not timed.
    if (!stbi_write_png(output_path, width, height, 1, out_seq, width)) {
        fprintf(stderr, "Error: could not save '%s'\n", output_path);
    } else {
        printf("\nSaved blurred image to '%s'\n", output_path);
    }

    stbi_image_free(in);
    free(out_seq);
    return 0;
}
