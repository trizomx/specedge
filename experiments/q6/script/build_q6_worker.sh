#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 ]]; then
    echo "Usage: bash script/build_q6_worker.sh LLAMA_SOURCE LLAMA_LIB_DIR OUTPUT" >&2
    exit 2
fi

source_dir=$(cd -- "$1" && pwd)
lib_dir=$(cd -- "$2" && pwd)
project_dir=$(cd -- "$(dirname -- "$0")/.." && pwd)

if [[ ! -f "$source_dir/include/llama.h" ]]; then
    echo "llama.cpp source is missing include/llama.h: $source_dir" >&2
    exit 1
fi

link_options=("-Wl,-rpath,$lib_dir")
if [[ $(uname -s) == Linux ]]; then
    link_options+=("-Wl,-rpath-link,$lib_dir")
    if [[ -n ${LD_LIBRARY_PATH:-} ]]; then
        link_options+=("-Wl,-rpath-link,$LD_LIBRARY_PATH")
    fi
fi

"${CXX:-c++}" -std=c++17 -O2 -Wall -Wextra \
    -I "$source_dir/include" -I "$source_dir/ggml/include" \
    "$project_dir/src/model/q6_worker.cpp" -L "$lib_dir" -lllama \
    "${link_options[@]}" -o "$3"
