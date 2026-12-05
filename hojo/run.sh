#!/usr/bin/env bash
set -euo pipefail

if (( $# < 5 || $# > 6 )) || [[ $1 != fp16 && $1 != w4a8 ]]; then
    printf 'Usage: %s {fp16|w4a8} HOJO_TTS ASSETS PROMPT PREFIX [REPEATS]\n' "$0" >&2
    exit 2
fi

mode=$1
binary=$(realpath "$2")
assets=$(realpath "$3")
prompt=$(realpath "$4")
prefix=$5
repeats=${6:-1}
if [[ ! $repeats =~ ^([1-9]|1[0-9]|20)$ ]]; then
    printf 'REPEATS must be between 1 and 20\n' >&2
    exit 2
fi
inputs=("$binary" "$prompt" "$assets/lm-fp16-source.bin" "$assets/decoder/"{20,44,68,92,116}.rknn)
if [[ $mode == w4a8 ]]; then
    inputs+=("$assets/g0" "$assets/g512")
fi
for path in "${inputs[@]}"; do
    if [[ ! -r $path ]]; then
        printf 'Missing input: %s\n' "$path" >&2
        exit 1
    fi
done

export OMP_NUM_THREADS=4
mkdir -p -- "$(dirname -- "$prefix")"
exec "$binary" "$mode" "$assets" "$prompt" "$prefix" "$repeats" 3>"$prefix.emitted.f32"
