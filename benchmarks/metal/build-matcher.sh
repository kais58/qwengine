#!/bin/sh
set -eu
# Build only the portable upstream matcher and its tokenizer. The caller chooses the output directory.
root=$(cd "$(dirname "$0")/../.." && pwd)
out=${1:?usage: build-matcher.sh OUTPUT_DIRECTORY}
py=${PYTHON:-python3}
mkdir -p "$out"
clang -O3 -fPIC -DUTF8PROC_STATIC -c "$root/third_party/utf8proc/utf8proc.c" -o "$out/utf8proc.o"
clang++ -std=c++20 -O3 -fPIC -bundle -undefined dynamic_lookup \
    -I"$root/include" -I"$root/src" -I"$root/third_party" \
    -I"$("$py" -c 'import sysconfig;print(sysconfig.get_path("include"))')" \
    -I"$("$py" -c 'import pybind11;print(pybind11.get_include())')" \
    "$root/benchmarks/metal/schema_matcher.cpp" "$root/src/text/structured_output.cpp" \
    "$root/src/text/tokenizer.cpp" "$root/src/text/unicode.cpp" "$out/utf8proc.o" \
    -o "$out/qwbench_schema$("$py" -c 'import sysconfig;print(sysconfig.get_config_var("EXT_SUFFIX"))')"
