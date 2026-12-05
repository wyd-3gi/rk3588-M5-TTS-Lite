#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
runtime=$(realpath "${1:-$root/sdk/lib/librknnrt.so}")
output=$(realpath -m "${2:-$root/build/hojo}")
base="$root/third_party/open_rknpu2_lm_infer/native/rk_npu_matmul"
source="$output/backend-source"
backend="$output/backend"
cc=${CC:-${CROSS_COMPILE:-}gcc}
cxx=${CXX:-${CROSS_COMPILE:-}g++}

if [[ ! -f $runtime ]]; then
    printf 'Missing Linux AArch64 Runtime: %s\n' "$runtime" >&2
    exit 1
fi
case $("$cxx" -dumpmachine) in
    aarch64*-linux*) ;;
    *) printf 'Set CROSS_COMPILE or CXX for AArch64 Linux\n' >&2; exit 1 ;;
esac

mkdir -p "$source"
cp -R "$base/CMakeLists.txt" "$base/include" "$base/src" "$source/"
patch --batch --forward -d "$source" -p1 < "$root/hojo/patches/grouped-w4a8.patch"
cmake_args=(-DCMAKE_C_COMPILER="$cc" -DCMAKE_CXX_COMPILER="$cxx" -DBUILD_TESTING=OFF)
if [[ $(uname -m) != aarch64 ]]; then
    cmake_args+=(-DCMAKE_SYSTEM_NAME=Linux -DCMAKE_SYSTEM_PROCESSOR=aarch64)
fi
cmake -S "$source" -B "$backend" "${cmake_args[@]}"
cmake --build "$backend" --target rk_npu_matmul --parallel "${BUILD_JOBS:-4}"
cp "$backend/librk_npu_matmul.so" "$output/"

"$cxx" -O3 -std=c++17 -march=armv8.2-a+fp16 -fopenmp -pthread \
    -I "$root/include" -I "$source/include" -I "$source/src" \
    "$root/hojo/src/stream.cpp" "$root/hojo/src/crop.cpp" "$root/hojo/src/istft_pocketfft.cpp" \
    -L "$output" -lrk_npu_matmul "$runtime" '-Wl,-rpath,$ORIGIN' -o "$output/hojo_tts"
