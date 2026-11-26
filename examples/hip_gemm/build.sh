#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROCM_PATH="${ROCM_PATH:-/opt/rocm}"

hipcc -shared -fPIC -O3 \
    -I"${ROCM_PATH}/include" \
    -L"${ROCM_PATH}/lib" \
    -Wl,-rpath,"${ROCM_PATH}/lib" \
    "${DIR}/hip_runner.cpp" \
    -lhiprtc \
    -o "${DIR}/libhip_runner.so"

echo "Built ${DIR}/libhip_runner.so"
