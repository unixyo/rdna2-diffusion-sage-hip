#!/bin/bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC_DIR="$REPO_DIR/src"
GPU_ARCH="${GPU_ARCH:-gfx1030}"
DEVSPACE_DIR="${DEVSPACE_DIR:-$REPO_DIR/../../..}"
if [ ! -d "$DEVSPACE_DIR/qwen-image-21-rdna2-lab01" ] && [ -n "${HOME:-}" ] && [ -d "$HOME/DevSpace" ]; then
    DEVSPACE_DIR="$HOME/DevSpace"
fi
QWEN_LAB_DIR="${QWEN_LAB_DIR:-$DEVSPACE_DIR/qwen-image-21-rdna2-lab01}"
DEFAULT_PYTHON="$QWEN_LAB_DIR/.venv/bin/python"
PYTHON_BIN="${PYTHON_BIN:-$DEFAULT_PYTHON}"
export PYTHONDONTWRITEBYTECODE=1
if [ "$GPU_ARCH" != gfx1030 ]; then
    echo "ERROR: This validated build requires gfx1030" >&2
    exit 1
fi
if [ ! -x "$PYTHON_BIN" ]; then
    echo "ERROR: Python binary not found at $PYTHON_BIN (export PYTHON_BIN=/path/to/rocm-venv/bin/python)" >&2
    exit 1
fi

build_hip() {
    local src="$1"
    local out="$2"
    local log="$3"
    echo "=== Building $(basename "$out") ($GPU_ARCH) ==="
    hipcc -O3 --offload-arch="$GPU_ARCH" -shared -fPIC \
        -Rpass-analysis=kernel-resource-usage \
        "$src" -o "$out" \
        2>&1 | tee "$log"

    local n_k n_vgpr n_sgpr n_scratch n_warn
    n_k=$(grep -c "Function Name:" "$log" || true)
    n_vgpr=$(grep -Ec "VGPRs Spill: [1-9]" "$log" || true)
    n_sgpr=$(grep -Ec "SGPRs Spill: [1-9]" "$log" || true)
    n_scratch=$(grep -Ec "ScratchSize \[bytes/lane\]: [1-9]" "$log" || true)
    n_warn=$(grep -ic "warning:" "$log" || true)
    echo "Summary ($(basename "$out")): kernels=$n_k vgpr_spills=$n_vgpr sgpr_spills=$n_sgpr scratch_gt0=$n_scratch warnings=$n_warn"
    if [ "$n_k" -eq 0 ] || [ "$n_vgpr" -ne 0 ] || [ "$n_sgpr" -ne 0 ] || [ "$n_scratch" -ne 0 ] || [ "$n_warn" -ne 0 ]; then
        echo "ERROR: Build quality gate failed for $(basename "$out")" >&2
        exit 1
    fi
}

for source in "$SRC_DIR"/*.hip; do
    name="$(basename "$source" .hip)"
    build_hip "$source" "$SRC_DIR/lib$name.so" "$SRC_DIR/${name}_build.log"
done

echo "=== Building ABI-specific PyTorch C++ shim ==="
"$PYTHON_BIN" -B "$REPO_DIR/bench/build_cpp.py"

echo "=== Build complete ==="
ls -lh "$SRC_DIR"/librdna2*.so
