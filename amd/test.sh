#!/usr/bin/env bash
# amd/test.sh               checks the kernels on the card, without a model (less than a minute)
# amd/test.sh MODEL.gguf    the same, then the speeds and the text, with Strata's kernels and with the new ones (about 10 minutes more)
# Ends with a short report to paste. Logs stay in amd/results-<time>/. Stop the server first: the test needs the whole card.
# Env: EXE (build-amd/strata-nemochonk)  DRAFTER (the file next to the model)  CTX (131072)  SIZES (4096,32768)  GEN (200)  XARGS (engine options)
set -euo pipefail
H=$(cd "$(dirname "$0")" && pwd)
EXE=${EXE:-$H/../build-amd/strata-nemochonk} CTX=${CTX:-131072} SIZES=${SIZES:-4096,32768} GEN=${GEN:-200} XARGS=${XARGS:-} M=${1:-}
S=${ROCM_PATH:-/opt/rocm}
case "$(uname -s)" in MINGW*|MSYS*)          # Windows, from Git Bash: the libraries of the HIP SDK, and the RAM as serve.py sets it
  S=${HIP_PATH:+$(cygpath -u "$HIP_PATH")}; S=${S:-$(ls -d "/c/Program Files/AMD/ROCm"/*/ 2>/dev/null | sort -V | tail -1)}
  export PATH="${S%/}/bin:$PATH" NCX_PAGEABLE_RAM_GIB=${NCX_PAGEABLE_RAM_GIB:-0} ;;
esac
[ -x "$EXE" ] || { echo "no program at $EXE: run amd/build.sh first"; exit 1; }
[ -z "$M" ] || [ -s "$M" ] || { echo "no model at $M"; exit 1; }
D=${DRAFTER:-$(dirname "$M")/NemoChonk-Nano-95B-A7B-DMTP5.strata}
O=$H/results-$(date +%Y%m%d-%H%M%S); mkdir -p "$O"; R=$O/report.txt
say() { printf '%s\n' "$*" | tee -a "$R"; }
trap '[ $? = 0 ] || echo "stopped; logs in $O"' EXIT

echo "[1] kernels, no model"
code=0; "$EXE" hiptest --exact --json "$O/kernels.json" 2> "$O/kernels.err" | tee "$O/kernels.txt" || code=$?
verdict=$(grep '^VERDICT' "$O/kernels.txt" || true)
say "card:    $(sed -n 's/^Card: //p' "$O/kernels.txt")"
say "system:  $(uname -sr), ROCm $(cat "$S/.info/version" 2>/dev/null || basename "$S"), $(sed -n 's/^model name.*: \(.*[^ ]\) *$/\1/p' /proc/cpuinfo | head -1), $(awk '/MemTotal/ {printf "%.0f GiB of RAM", $2 / 1048576}' /proc/meminfo)"
say "program: $(sha256sum "$EXE" | cut -c1-12), commit $(git -C "$H" rev-parse --short HEAD 2>/dev/null || echo '?')"
say "kernels: ${verdict:-stopped before the end, see kernels.txt and kernels.err}"
[ $code = 0 ] || { say "speed:   not measured"; exit $code; }
[ -n "$M" ] || { echo; echo "Report: $R. With a model file as argument, the speeds are measured too."; exit 0; }

# the limits of serve.py, for the card and for the RAM
for p in python python3; do L=$(cd "$H" && $p -B -c 'import serve; print(f"--vram-gib {serve.vram_limit():.1f} --ram-gib {serve.ram_limit():.1f}")' 2> "$O/limits.err") && break; done
case " $XARGS " in *" --vram-gib "*) ;; *) [ -n "$L" ] || { tail -1 "$O/limits.err"; exit 1; }; XARGS="$L $XARGS" ;; esac
engine() {   # file name, NCX_R3, command and its options
  local f=$1 r3=$2; shift 2
  # the two switches are for Strata's kernels: what rdna3-moe-tuning sets; the new ones set them, and others, by themselves
  NCX_R3=$r3 NCX_OVERLAP=${NCX_OVERLAP:-1} NCX_SH_EARLY=${NCX_SH_EARLY:-1} timeout 900 "$EXE" "$1" --model "$M" --ctx "$CTX" --prompts "$H/prompts.json" $XARGS "${@:2}" > "$O/$f.txt" 2> "$O/$f.log"
}
must() { engine "$@" || { say "stopped (code $?): $(tail -1 "$O/$1.log")"; exit 1; }; }
speed() {   # label, file name, NCX_R3
  echo "[2] $1 ..."
  must "$2" "$3" bench --ids "2048,$SIZES" --gen "$GEN" --out "$O/$2.json"
  local l; l=$(printf '%-24s' "$1")
  for n in ${SIZES//,/ }; do l+=$(printf '%13s' "$(sed -n "s/^\[bench\] prefill $n tokens: .* = \([0-9.]*\) tok.*/\1/p" "$O/$2.log")"); done     # 2048 warms the kernels up: not reported
  say "$l$(printf '%13s' "$(sed -n 's/^\[bench\] decode .* = \([0-9.]*\) tok.*/\1/p' "$O/$2.log")")"
}
text() { must "$1" "$2" gen --first-prompt 1 --max-prompts 1 --gen 64; sed -n 's/^GEN .* tok\/s) ://p' "$O/$1.txt" > "$O/$1.ids"; }
say ""
say "model:   $(basename "$M"), $(stat -Lc %s "$M") bytes, options: ${XARGS:-none}"
say "$(printf '%-24s' 'tokens per second'; for n in ${SIZES//,/ }; do printf '%13s' "read $n"; done; printf '%13s' 'one by one*')"
speed "new kernels, 1" new-1 1
speed "Strata's kernels" old-1 0
speed "new kernels, 2" new-2 1
say "* written one token at a time, without the drafter"
draft() {   # label, file name, temperature
  # NCX_READ_CPU=0: short prompts are read by the card alone, so that a text can be written twice and compared
  local code=0; NCX_READ_CPU=0 engine "$2" 1 spec2 --dmtp5 "$D" --gen "$GEN" $([ $3 = 0 ] || echo "--temp 1 --seed 1") || code=$?
  say "$1: $(sed -n 's/^SPEC2 \(short\|long\) .*| spec .*(\([0-9.]*\) t\/s).*identical \([A-Z]*\).*/\1 prompt \2 (same text: \3)/p' "$O/$2.txt" | paste -sd, | sed 's/,/, /g')"
  [ $code = 0 ] || say "  stopped (code $code): $(tail -1 "$O/$2.log" | cut -c1-300)"
  return $code
}
if [ -s "$D" ]; then
  for t in 0 1; do
    echo "[3] writing with the drafter, temperature $t ..."
    # the new way needs three queues that run side by side: if it stops, the same thing layer by layer tells where the fault is
    draft "with the drafter, temperature $t" "draft-$t" $t || NCX_R3_AHEAD=0 draft "  with NCX_R3_AHEAD=0" "draft-$t-layers" $t || true
  done
else
  say "no drafter at $D: writing with it is not measured"
fi
echo "[4] text written after 32,800 tokens, with both sets of kernels ..."
text old-text 0; text new-text 1
say "text:    $(paste -d' ' <(tr ' ' '\n' < "$O/old-text.ids" | grep .) <(tr ' ' '\n' < "$O/new-text.ids" | grep .) | awk '$1 != $2 {exit} {n++} END {print n + 0}') of the first 64 tokens in a row are the same with both"
say "paths:   $(grep -hoE 'decode: [a-z][^(]*|KV cache: [a-z][^(]*|NCX_R3_[A-Z_]*: [^(]*' "$O"/draft-0*.log "$O"/new-1.log 2>/dev/null | sort -u | paste -sd'|' | sed 's/ *|/ | /g')"
say "memory:  $(grep -hoE 'GPU used .*GiB of [0-9.]+ GiB' "$O/new-1.log" | head -1)"
echo; echo "Please paste this back:"; echo; cat "$R"
