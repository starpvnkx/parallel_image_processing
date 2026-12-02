#!/bin/bash
#
# Compiles the four programs and runs each one on every test image.
#
#   - Each program's full output is saved in results/<method>_<operation>_<image>.txt
#   - The output images are saved in results/images/ (not committed to git)
#   - Information about the machine is saved in results/system.txt
#
# Usage (from the project folder):
#   ./run_benchmarks.sh
#
# Then build the summary tables with:
#   python3 summarize_results.py

set -e                      # stop at the first error (for example, an output check that fails)
cd "$(dirname "$0")"        # always run from the project folder

IMAGES="portrait_512 landscape_512 portrait_1024 landscape_1024"
FACTORS="0.5 2.0"

mkdir -p results/images

echo "== Compiling"
gcc -O2 -fopenmp openmp/laplacian_sharpen.c -o openmp/laplacian_sharpen -lm
gcc -O2 -fopenmp openmp/nearest_neighbor.c -o openmp/nearest_neighbor -lm
nvcc -O2 -arch=native cuda/laplacian_sharpen.cu -o cuda/laplacian_sharpen
nvcc -O2 -arch=native cuda/nearest_neighbor.cu -o cuda/nearest_neighbor

echo "== Saving machine information"
{
    echo "Date: $(date)"
    echo "CPU: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | xargs)"
    echo "CPU cores: $(nproc)"
    echo "CPU frequency governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo unknown)"
    echo "GPU: $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null || echo unknown)"
    echo "gcc: $(gcc --version | head -n1)"
    echo "nvcc: $(nvcc --version | tail -n1)"
} > results/system.txt
cat results/system.txt

for method in openmp cuda; do
    for image in $IMAGES; do
        echo "== $method sharpen $image"
        ./$method/laplacian_sharpen images/$image.png \
            results/images/${method}_sharpen_$image.png \
            > results/${method}_sharpen_$image.txt

        for factor in $FACTORS; do
            echo "== $method nearest x$factor $image"
            ./$method/nearest_neighbor images/$image.png $factor \
                results/images/${method}_nearest_x${factor}_$image.png \
                > results/${method}_nearest_x${factor}_$image.txt
        done
    done
done

echo
echo "Done. Results are in results/. Next: python3 summarize_results.py"
