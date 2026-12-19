#!/usr/bin/env bash
# Check that a freshly rented cloud GPU instance is ready for building and profiling.
#
# On the instance:
#   git clone https://github.com/thickett/programming_massively_parallel_programs.git
#   cd programming_massively_parallel_programs
#   bash scripts/cloud_setup.sh
#
# It checks the GPU, the CUDA compiler and Nsight Compute, then profiles a tiny kernel.
# If profiling is blocked (ERR_NVGPUCTRPERM), destroy the instance and try another host or a VM.

set -uo pipefail

# CUDA is often installed but not on PATH.
for d in /usr/local/cuda/bin /opt/nvidia/nsight-compute/*; do
    [[ -d "$d" ]] && PATH="$d:$PATH"
done
export PATH

ok()   { echo "  [OK]   $*"; }
fail() { echo "  [FAIL] $*"; FAILED=1; }
FAILED=0

echo "== GPU"
if ! command -v nvidia-smi >/dev/null; then
    fail "nvidia-smi not found: this instance has no visible GPU"; exit 1
fi
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)   # e.g. 8.9
ARCH="sm_${CC/./}"                                                          # e.g. sm_89
ok "$GPU_NAME (compute capability $CC -> -arch=$ARCH)"

echo "== CUDA compiler"
if command -v nvcc >/dev/null; then
    ok "$(nvcc --version | grep release)"
else
    fail "nvcc not found. Pick an image with the CUDA toolkit (a 'devel' image, not 'runtime')"
fi

echo "== Nsight Compute"
if command -v ncu >/dev/null; then
    ok "$(ncu --version | tail -1)"
else
    fail "ncu not found. Try: sudo apt-get install -y nsight-compute  (or the cuda-toolkit package)"
fi

if [[ $FAILED -ne 0 ]]; then echo; echo "Fix the failures above, then rerun."; exit 1; fi

echo "== Build and profile a test kernel"
TMP=$(mktemp -d)
cat > "$TMP/probe.cu" <<'EOF'
#include <cstdio>
__global__ void scale(float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= 2.0f;
}
int main() {
    const int n = 1 << 24;
    float* x;
    cudaMalloc(&x, n * sizeof(float));
    scale<<<(n + 255) / 256, 256>>>(x, n);
    cudaError_t e = cudaDeviceSynchronize();
    printf("kernel: %s\n", cudaGetErrorString(e));
    cudaFree(x);
    return e != cudaSuccess;
}
EOF

if nvcc -arch="$ARCH" -O2 -Wno-deprecated-gpu-targets -o "$TMP/probe" "$TMP/probe.cu" && "$TMP/probe" >/dev/null; then
    ok "compiled and ran a kernel for $ARCH"
else
    fail "could not build or run a test kernel"; exit 1
fi

NCU_OUT=$(ncu --metrics dram__bytes_read.sum,gpu__time_duration.sum "$TMP/probe" 2>&1)
if grep -q "ERR_NVGPUCTRPERM" <<<"$NCU_OUT"; then
    fail "no permission to read GPU performance counters (ERR_NVGPUCTRPERM)."
    echo "         This host blocks profiling. Destroy the instance and try another host,"
    echo "         or use a full VM where you have root."
    exit 1
elif grep -q "dram__bytes_read.sum" <<<"$NCU_OUT"; then
    ok "ncu can read hardware counters:"
    grep -E "dram__bytes_read.sum|gpu__time_duration.sum" <<<"$NCU_OUT" | sed 's/^/         /'
else
    fail "ncu did not report metrics. Its output:"
    echo "$NCU_OUT" | tail -15 | sed 's/^/         /'
    exit 1
fi
rm -rf "$TMP"

echo
echo "Ready. Build exercises with:  nvcc -arch=$ARCH -O2 -o prog file.cu"
echo "Profile with:                 ncu --set full -o report ./prog"
echo "Download the report locally:  scp -P <port> <user>@<host>:<path>/report.ncu-rep ."
