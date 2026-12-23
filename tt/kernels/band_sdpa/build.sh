#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out="$here/native"
mkdir -p "$out"
cp "$here/private_reader.hpp" "$here/band_geometry.hpp" "$out/"
kernels="$TT_METAL_HOME/ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels"
cp "$kernels/dataflow/reader_interleaved.cpp" "$out/reader.cpp"
cp "$kernels/compute/sdpa.cpp" "$out/compute.cpp"
cp "$kernels/compute/compute_streaming.hpp" "$out/stream.hpp"
patch -s --fuzz=0 -d "$out" -p0 < "$here/ttnn.patch"
cp "$kernels/dataflow/writer_interleaved.cpp" "$out/prompt_writer.cpp"
patch -s --fuzz=0 -d "$out" -p0 < "$here/prompt_stride.patch"
decode="$TT_METAL_HOME/ttnn/cpp/ttnn/operations/transformer/sdpa_decode/device/kernels"
mkdir -p "$out/decode"
cp "$decode/dataflow/reader_decode_all.cpp" "$decode/dataflow/writer_decode_all.cpp" \
   "$decode/compute/sdpa_flash_decode.cpp" "$out/decode/"
patch -s --fuzz=0 -d "$out/decode" -p0 < "$here/decode_position.patch"
patch -s --fuzz=0 -d "$out/decode" -p0 < "$here/decode_sink.patch"
patch -s --fuzz=0 -d "$out/decode" -p0 < "$here/decode_relative.patch"
patch -s --fuzz=0 -d "$out/decode" -p0 < "$here/decode_live_table.patch"
patch -s --fuzz=0 -d "$out/decode" -p0 < "$here/decode_kv_burst.patch"
mkdir -p "$out/decode_far"
cp "$out/decode/"*.cpp "$out/decode_far/"
patch -s --fuzz=0 -d "$out/decode_far" -p0 < "$here/decode_far_mask.patch"
# Mark the generated TTNN derivatives. Keep their original license headers.
for source in "$out"/{reader.cpp,compute.cpp,stream.hpp,prompt_writer.cpp} "$out"/{decode,decode_far}/*.cpp; do
    sed -i '1i// Modified for Inkling on P150. See tt/kernels/band_sdpa and NOTICE.' "$source"
done
# Apply the segmented BF16 reduction to the modified upstream stream.
patch -s --fuzz=0 -d "$out" -p0 < "$here/segment.patch"
cd "$TT_METAL_HOME"
incs=(-Ibuild_Release/include/tracy -Ittnn/cpp -Ittnn/api -Itt_metal/api -Itt_metal -I. -Ibuild_Release/include -Ibuild_Release/include/tt-metalium -I/usr/include/python3.10)
for inc in .cpmcache/reflect/* .cpmcache/nanobind/*/include .cpmcache/*/*/include; do incs+=(-I"$inc"); done
clang++-20 -std=c++20 -O2 -shared -fPIC -fvisibility=hidden -Wno-unknown-warning-option "${incs[@]}" "$here/binding.cpp" -o "$out/ink_cut.so" -Lbuild_Release/lib -Wl,-rpath,"$TT_METAL_HOME/build_Release/lib" -l:_ttnncpp.so -ltt_metal build_Release/ttnn/libnanobind-static-abi3.a
