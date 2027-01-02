#!/usr/bin/env bash
# amd/build.sh - builds build-amd/strata-nemochonk for the RX 7900 XTX (gfx1100). Downloads nothing, installs nothing.
# amd/build.sh qwen4 - the engine of Qwen4-35B-A3B instead, and the programs that check it: build-amd-qwen4/strata, build-amd-qwen4/q4r-*
# Needs ROCm 7.2 or newer (packages hip-dev, hipblas-dev, rocm-llvm and rocm-device-libs), cmake 3.24 or newer and ninja.
# Env: ROCM_PATH (/opt/rocm)  ARCH (gfx1100)  BUILD (build-amd)  JOBS (all cores)
set -euo pipefail
cd "$(dirname "$0")/.."
if [ "${1:-nano}" = qwen4 ]; then
  N=build-amd-qwen4 S=engine P=strata T="strata q4r-layer q4r-lean q4r-more q4r-draft q4r-select q4r-sieve"
  O="-DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_BUILD_TESTS=OFF -DSTRATA_BUILD_SPLIT=OFF -DSTRATA_BUILD_INKLING=OFF -DSTRATA_BUILD_INKLING2=OFF
    -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_GEOMETRY=q4_lite -DSTRATA_Q4S=OFF -DSTRATA_Q4R_PROBES=ON -DCMAKE_HIP_ARCHITECTURES=${ARCH:-gfx1100}"
else
  N=build-amd S=engine/src/nemochonk/hip P=strata-nemochonk T=ncx O="-DNC_HIP_ARCH=${ARCH:-gfx1100}"
fi
R=${ROCM_PATH:-/opt/rocm} B=${BUILD:-$N}; L=$B.log
for t in cmake ninja; do command -v $t >/dev/null || { echo "$t is missing"; exit 1; }; done
if [ ! -d "$R" ]; then H=$(hipconfig --rocmpath 2>/dev/null) || { echo "ROCm is not in $R: set ROCM_PATH"; exit 1; }; R=$H; fi          # Fedora has it elsewhere
for C in "$R/llvm/bin" "$R/lib/llvm/bin" "$(hipconfig --hipclangpath 2>/dev/null)" ''; do if [ -x "$C/clang++" ]; then break; fi; done
[ -n "$C" ] || { echo "no ROCm compiler in $R/llvm/bin: set ROCM_PATH"; exit 1; }
F="--rocm-path=$R"; if [ -d "$R/amdgcn/bitcode" ]; then F+=" --rocm-device-lib-path=$R/amdgcn/bitcode"; fi
echo "configuring ..."
# shellcheck disable=SC2086 # several options, several targets
cmake -G Ninja -S $S -B "$B" -DCMAKE_BUILD_TYPE=Release $O \
  -DCMAKE_C_COMPILER="$C/clang" -DCMAKE_CXX_COMPILER="$C/clang++" -DCMAKE_HIP_COMPILER="$C/clang++" \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT="$R" -DCMAKE_PREFIX_PATH="$R" "-DCMAKE_HIP_FLAGS=$F" > "$L" 2>&1 ||
  { tail -30 "$L"; if grep -q 'ROCm device library' "$L"; then echo "The package rocm-device-libs is missing."; fi; exit 1; }
echo "compiling, a few minutes (log: $L) ..."
nice cmake --build "$B" --target $T -j "${JOBS:-$(nproc)}" >> "$L" 2>&1 || { grep -m5 -A6 'error:' "$L" || tail -30 "$L"; exit 1; }
echo "ready: $B/$P"
