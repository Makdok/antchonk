#!/usr/bin/env bash
# amd/build.sh - builds build-amd/strata-nemochonk for the RX 7900 XTX (gfx1100). Downloads nothing, installs nothing.
# Needs ROCm 7.2 or newer (packages hip-dev, hipblas-dev, rocm-llvm and rocm-device-libs), cmake 3.24 or newer and ninja.
# Env: ROCM_PATH (/opt/rocm)  ARCH (gfx1100)  BUILD (build-amd)  JOBS (all cores)
set -euo pipefail
cd "$(dirname "$0")/.."
R=${ROCM_PATH:-/opt/rocm} B=${BUILD:-build-amd} L=${BUILD:-build-amd}.log
for t in cmake ninja; do command -v $t >/dev/null || { echo "$t is missing"; exit 1; }; done
if [ ! -d "$R" ]; then N=$(hipconfig --rocmpath 2>/dev/null) || { echo "ROCm is not in $R: set ROCM_PATH"; exit 1; }; R=$N; fi          # Fedora has it elsewhere
for C in "$R/llvm/bin" "$R/lib/llvm/bin" "$(hipconfig --hipclangpath 2>/dev/null)" ''; do if [ -x "$C/clang++" ]; then break; fi; done
[ -n "$C" ] || { echo "no ROCm compiler in $R/llvm/bin: set ROCM_PATH"; exit 1; }
F="--rocm-path=$R"; if [ -d "$R/amdgcn/bitcode" ]; then F+=" --rocm-device-lib-path=$R/amdgcn/bitcode"; fi
echo "configuring ..."
cmake -G Ninja -S engine/src/nemochonk/hip -B "$B" -DCMAKE_BUILD_TYPE=Release -DNC_HIP_ARCH="${ARCH:-gfx1100}" \
  -DCMAKE_C_COMPILER="$C/clang" -DCMAKE_CXX_COMPILER="$C/clang++" -DCMAKE_HIP_COMPILER="$C/clang++" \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT="$R" -DCMAKE_PREFIX_PATH="$R" "-DCMAKE_HIP_FLAGS=$F" > "$L" 2>&1 ||
  { tail -30 "$L"; if grep -q 'ROCm device library' "$L"; then echo "The package rocm-device-libs is missing."; fi; exit 1; }
echo "compiling, a few minutes (log: $L) ..."
nice cmake --build "$B" --target ncx -j "${JOBS:-$(nproc)}" >> "$L" 2>&1 || { grep -m5 -A6 'error:' "$L" || tail -30 "$L"; exit 1; }
echo "ready: $PWD/$B/strata-nemochonk"
