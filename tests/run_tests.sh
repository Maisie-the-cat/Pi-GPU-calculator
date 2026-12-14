#!/bin/bash
# Known-digit tests: 100, 1000 (exact), 10000 (prefix+length),
# non-power-of-two chunking, GPU-vs-CPU if an OpenCL device exists.
set -u
BIN="${1:-./pi_gpu}"
REF="$(dirname "$0")/pi_reference_1000.txt"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
fail=0
check() { # digits extra-args...
  local digits="$1"; shift
  local out="$TMP/pi_${digits}_$RANDOM.txt"
  if ! timeout 120 "$BIN" --digits "$digits" --output "$out" --force --quiet "$@"; then
    echo "FAIL: run digits=$digits args=$*"; fail=1; return
  fi
  python3 - "$out" "$REF" "$digits" <<'PY' || fail=1
import sys
out, ref, digits = sys.argv[1], sys.argv[2], int(sys.argv[3])
got = open(out).read().replace("\n","").replace("3.","",1)
refd = open(ref).read().strip()[1:]  # decimals only
assert len(got) == digits, f"length {len(got)} != {digits}"
n = min(digits, len(refd))
assert got[:n] == refd[:n], f"prefix mismatch at digits={digits}"
print(f"ok: {digits} digits verified ({n} against reference)")
PY
}
check 100
check 1000
check 10000
# Non-power-of-two term counts / odd chunk sizes exercise merge leftovers
check 1000 --chunk-terms 7
check 1000 --chunk-terms 1
check 999 --threads 1
check 1000 --threads 4
# Checkpoint/resume round-trip
timeout 60 "$BIN" --digits 5000 --chunk-terms 10 --checkpoint "$TMP/ck" \
  --output "$TMP/ck.txt" --force --quiet || { echo "FAIL checkpoint run"; fail=1; }
timeout 60 "$BIN" --digits 5000 --chunk-terms 10 --checkpoint "$TMP/ck" --resume \
  --output "$TMP/ck2.txt" --force --quiet || { echo "FAIL resume run"; fail=1; }
cmp -s "$TMP/ck.txt" "$TMP/ck2.txt" && echo "ok: checkpoint/resume identical" || { echo "FAIL checkpoint mismatch"; fail=1; }
# Refuse overwrite without --force
if timeout 30 "$BIN" --digits 100 --output "$TMP/ck.txt" --quiet 2>/dev/null; then
  echo "FAIL: overwrite without --force succeeded"; fail=1
else echo "ok: overwrite refused without --force"; fi
# GPU path if a device is present (POCL CPU device counts for kernel validation)
if timeout 120 "$BIN" --digits 1000 --gpu-required --output "$TMP/gpu.txt" --force --quiet; then
  python3 - "$TMP/gpu.txt" "$REF" <<'PY' || fail=1
import sys
got=open(sys.argv[1]).read().replace("\n","").replace("3.","",1)
ref=open(sys.argv[2]).read().strip()[1:]
assert got==ref[:1000], "GPU result mismatch"
print("ok: GPU/OpenCL leaf path verified against reference")
PY
else
  echo "note: no OpenCL device available, GPU path not tested here"
fi
[[ "$fail" -eq 0 ]] && echo "ALL TESTS PASSED" || echo "TESTS FAILED"
exit "$fail"
