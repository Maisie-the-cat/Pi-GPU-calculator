#!/usr/bin/env bash
# setup-pi-gpu-distrobox.sh
#
# One-script Steam Deck test for Pi-GPU-calculator's experimental OpenCL
# --gpu path, using an Arch Linux Distrobox container with Mesa Rusticl.
#
# Usage:
#   chmod +x setup-pi-gpu-distrobox.sh
#   ./setup-pi-gpu-distrobox.sh
#
# What it does:
#   Phase 0  Host (SteamOS) enumeration      -> ~/pi-gpu-test/phase0-host.log
#   Phase 1  Create/reuse Distrobox "pi-gpu" (Arch) and install packages
#                                             -> ~/pi-gpu-test/phase1-setup.log
#   Phase 2  OpenCL enumeration matrix       -> ~/pi-gpu-test/phase2-clinfo.log
#   Phase 3  Clone, build (make deck), CPU baseline, and --gpu-required
#            correctness checks vs CPU output (only if a GPU device is found)
#                                             -> ~/pi-gpu-test/phase3-build-test.log
#   Prints a final verdict and the log paths to send to Cypher.
#
# Safety:
#   - NEVER disables SteamOS read-only mode, NEVER runs sudo/pacman on host.
#   - Everything lives in your home directory and one Distrobox container.
#     (sudo is used only INSIDE the container, which is container-local.)
#   - If distrobox/podman are missing, it installs them into ~/.local only,
#     with a printed notice. No host system changes.
#   - Cleanup is NOT run for you; the command is printed at the end.
#
# Environment variables:
#   PI_GPU_RECREATE=1   Delete and recreate the pi-gpu container first.
#   PI_GPU_SKIP_100K=1  Skip the 100,000-digit timing comparison.
#
# Expected: first run roughly 5-15 minutes (image pull + package install,
# network dependent), about 2-4 GB disk. Re-runs are much faster.
# Plug the Deck in. Ctrl-C is safe; just re-run the script.
#
# Based on steam-deck-opencl-test-plan.md (2026-12-15). Untested on a real
# Steam Deck at time of writing; log files capture everything needed to
# diagnose failures.

set -euo pipefail

CONTAINER="pi-gpu"
IMAGE="docker.io/library/archlinux:latest"
REPO_URL="https://github.com/Maisie-the-cat/Pi-GPU-calculator.git"
TEST_DIR="$HOME/pi-gpu-test"
REPO_DIR="$TEST_DIR/Pi-GPU-calculator"
export PATH="$HOME/.local/bin:$PATH"

FAILURES=0
GPU_VERDICT="unknown"   # gpu | cpu | none | unknown

log()  { printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*"; }
warn() { printf '[%s] WARNING: %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*"; }
die()  { printf '[%s] ERROR: %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" >&2; exit 1; }

usage() {
    cat <<'EOF'
Usage: ./setup-pi-gpu-distrobox.sh [--help]

Creates/reuses an Arch Distrobox container ("pi-gpu") on your Steam Deck,
installs Mesa Rusticl OpenCL, checks whether the vangogh GPU appears as an
OpenCL device, and if so verifies Pi-GPU-calculator --gpu-required output
against the verified CPU path at 100 / 1,000 / 10,000 digits plus a
100,000-digit timing comparison.

Logs are written to ~/pi-gpu-test/ -- send them to Cypher afterwards.
No host sudo, no SteamOS read-only changes. Cleanup command is printed,
not run.

Environment:
  PI_GPU_RECREATE=1   Delete and recreate the container first.
  PI_GPU_SKIP_100K=1  Skip the 100,000-digit timing comparison.
EOF
}

case "${1:-}" in
    -h|--help) usage; exit 0 ;;
    "") ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
esac

mkdir -p "$TEST_DIR"

# ---------------------------------------------------------------- preflight
log "Pi-GPU Distrobox test starting. Logs: $TEST_DIR"

if grep -qi 'steamos\|steam deck\|holo' /etc/os-release 2>/dev/null; then
    log "SteamOS detected."
else
    warn "This does not look like SteamOS (/etc/os-release). Continuing anyway;"
    warn "results may not reflect a Steam Deck."
fi

# Disk space: container + packages estimated 2-4 GB.
AVAIL_KB="$(df -Pk "$HOME" | awk 'NR==2 {print $4}')"
AVAIL_GB="$(awk -v kb="${AVAIL_KB:-0}" 'BEGIN {printf "%.1f", kb/1048576}')"
log "Free space in \$HOME: ${AVAIL_GB} GB"
if [ "${AVAIL_KB:-0}" -lt 2097152 ]; then
    die "Less than 2 GB free in \$HOME. Free up space (container needs ~2-4 GB) and re-run."
elif [ "${AVAIL_KB:-0}" -lt 5242880 ]; then
    warn "Less than 5 GB free; the container may need 2-4 GB. Continuing, but"
    warn "if the image pull or package install runs out of space, free space and re-run."
fi

# ------------------------------------------------- phase 0: host enumeration
log "Phase 0: host enumeration -> $TEST_DIR/phase0-host.log"
{
    echo "== date =="; date
    echo "== os =="; grep -E '^(NAME|VERSION|BUILD_ID)=' /etc/os-release 2>/dev/null || cat /etc/os-release 2>/dev/null || echo "no /etc/os-release"
    echo "== kernel =="; uname -a
    echo "== free space =="; df -h "$HOME" | tail -1
    echo "== /dev/dri =="; ls -l /dev/dri 2>&1 || echo "no /dev/dri"
    echo "== id/groups =="; id
    echo "== distrobox/podman =="
    command -v distrobox || echo "distrobox: not found"
    command -v podman    || echo "podman: not found"
    distrobox --version 2>&1 || true
    podman --version 2>&1 || true
    echo "== host clinfo =="
    if command -v clinfo >/dev/null 2>&1; then
        clinfo --list 2>&1 || true
        echo "-- with RUSTICL_ENABLE=radeonsi --"
        RUSTICL_ENABLE=radeonsi clinfo --list 2>&1 || true
    else
        echo "no clinfo on host (expected on stock SteamOS)"
    fi
    echo "== host OpenCL vendors =="; ls -l /etc/OpenCL/vendors/ 2>&1 || echo "none"
} > "$TEST_DIR/phase0-host.log" 2>&1 || true
log "Phase 0 done."

# ------------------------------------------- distrobox / podman availability
install_to_local() {
    # $1 = installer URL, $2 = display name. Home-directory install only.
    local url="$1" name="$2"
    warn "$name not found. Installing $name into ~/.local (no sudo, no host"
    warn "system changes) from: $url"
    curl -fsSL "$url" | sh -s -- --prefix "$HOME/.local" \
        || die "$name install failed. See $TEST_DIR/phase0-host.log and send it to Cypher."
    hash -r
}

if ! command -v distrobox >/dev/null 2>&1; then
    install_to_local "https://raw.githubusercontent.com/89luca89/distrobox/main/install" "distrobox"
fi
if ! command -v podman >/dev/null 2>&1; then
    install_to_local "https://raw.githubusercontent.com/89luca89/distrobox/main/extras/install-podman" "podman"
fi
command -v distrobox >/dev/null 2>&1 || die "distrobox still not available; cannot continue without host changes. Send $TEST_DIR/phase0-host.log to Cypher."
command -v podman    >/dev/null 2>&1 || die "podman still not available; cannot continue without host changes. Send $TEST_DIR/phase0-host.log to Cypher."
log "Using $(distrobox --version 2>/dev/null || echo distrobox), $(podman --version 2>/dev/null || echo podman)"

# ------------------------------------------------ phase 1: container + pkgs
container_exists() {
    distrobox list --no-color 2>/dev/null \
        | awk -F'|' 'NR>1 {gsub(/^[ \t]+|[ \t]+$/, "", $2); print $2}' \
        | grep -Fxq "$CONTAINER"
}

if container_exists && [ "${PI_GPU_RECREATE:-0}" = "1" ]; then
    log "PI_GPU_RECREATE=1: removing existing container '$CONTAINER'..."
    distrobox rm --force "$CONTAINER" || die "Could not remove container $CONTAINER."
fi

CREATE_FLAGS=(--name "$CONTAINER" --image "$IMAGE")
# Non-interactive flag name varies by version; add it only if supported.
if distrobox create --help 2>&1 | grep -q -- '--yes'; then
    CREATE_FLAGS+=(--yes)
fi

{
    echo "== $(date) phase 1: container setup =="
    if container_exists; then
        echo "Container '$CONTAINER' already exists; reusing it."
    else
        echo "Creating container '$CONTAINER' from $IMAGE"
        echo "(first run pulls the image; a few minutes is normal)"
        distrobox create "${CREATE_FLAGS[@]}"
    fi
} 2>&1 | tee "$TEST_DIR/phase1-setup.log" || die "Container creation failed. Send $TEST_DIR/phase1-setup.log to Cypher."

# Inner scripts live in the shared home directory, so the container can run
# them directly. This avoids fragile nested quoting.
cat > "$TEST_DIR/.inner-install.sh" <<'INNER_EOF'
#!/usr/bin/env bash
# Runs INSIDE the pi-gpu container. sudo here is container-local and safe.
set -uo pipefail
echo "== container: $(grep -E '^NAME=' /etc/os-release 2>/dev/null) =="
echo "== /dev/dri inside container =="; ls -l /dev/dri 2>&1 || echo "no /dev/dri inside container"
if [ ! -e /etc/pacman.d/gnupg/pubring.gpg ]; then
    echo "Initialising pacman keyring..."
    sudo pacman-key --init || exit 1
    sudo pacman-key --populate archlinux || exit 1
fi
PKGS=(base-devel git mesa ocl-icd opencl-headers clinfo gmp python)
echo "Installing: ${PKGS[*]} opencl-mesa"
if sudo pacman -Syu --noconfirm --needed "${PKGS[@]}" opencl-mesa; then
    echo "Package install OK (opencl-mesa)."
    exit 0
fi
echo "Install with opencl-mesa failed; retrying with older name opencl-rusticl-mesa..."
if sudo pacman -Syu --noconfirm --needed "${PKGS[@]}" opencl-rusticl-mesa; then
    echo "Package install OK (opencl-rusticl-mesa fallback)."
    exit 0
fi
echo "ERROR: package install failed with both opencl-mesa and opencl-rusticl-mesa."
exit 1
INNER_EOF

log "Phase 1: installing packages inside container (first run takes minutes)..."
if distrobox enter "$CONTAINER" -- bash "$TEST_DIR/.inner-install.sh" 2>&1 \
        | tee -a "$TEST_DIR/phase1-setup.log"; then
    log "Phase 1 done."
else
    die "Package install inside container failed. Send $TEST_DIR/phase1-setup.log to Cypher."
fi

# --------------------------------------------- phase 2: enumeration matrix
cat > "$TEST_DIR/.inner-clinfo.sh" <<'INNER_EOF'
#!/usr/bin/env bash
# Runs INSIDE the pi-gpu container. Writes verdict to .gpu-verdict:
#   gpu  = an OpenCL GPU device is visible (with RUSTICL_ENABLE=radeonsi)
#   cpu  = only CPU OpenCL device(s)
#   none = no platforms/devices at all
set -uo pipefail
cd "$HOME/pi-gpu-test" || exit 1
echo "== /dev/dri =="; ls -l /dev/dri 2>&1 || echo "no /dev/dri"
echo "== /etc/OpenCL/vendors =="; ls -l /etc/OpenCL/vendors/ 2>&1 || echo "none"
echo "== clinfo --list (plain) =="
clinfo --list 2>&1 || echo "(clinfo exited non-zero; often means no platforms)"
echo "== clinfo --list (RUSTICL_ENABLE=radeonsi) =="
RUSTICL_ENABLE=radeonsi clinfo --list 2>&1 || echo "(clinfo exited non-zero)"
echo "== full clinfo (RUSTICL_ENABLE=radeonsi) =="
RUSTICL_ENABLE=radeonsi clinfo > .clinfo-full.txt 2>&1 || true
cat .clinfo-full.txt

VERDICT="none"
if grep -qiE 'Device Type[[:space:]]+GPU' .clinfo-full.txt \
   || grep -qiE 'vangogh|radeonsi|AMD Custom GPU' .clinfo-full.txt; then
    VERDICT="gpu"
elif grep -qiE 'Device Type[[:space:]]+CPU' .clinfo-full.txt; then
    VERDICT="cpu"
fi
printf '%s\n' "$VERDICT" > .gpu-verdict
echo "VERDICT: $VERDICT"
INNER_EOF

log "Phase 2: OpenCL enumeration -> $TEST_DIR/phase2-clinfo.log"
distrobox enter "$CONTAINER" -- bash "$TEST_DIR/.inner-clinfo.sh" 2>&1 \
    | tee "$TEST_DIR/phase2-clinfo.log" || true
GPU_VERDICT="$(cat "$TEST_DIR/.gpu-verdict" 2>/dev/null || echo unknown)"

case "$GPU_VERDICT" in
    gpu)  log "VERDICT: OpenCL GPU device FOUND in container. Testing --gpu-required next." ;;
    cpu)  warn "VERDICT: only a CPU OpenCL device. No GPU acceleration route found;"
          warn "GPU runs will be skipped. This is still a useful result -- send the logs." ;;
    none) warn "VERDICT: no OpenCL platforms/devices at all, even in the container."
          warn "GPU runs will be skipped. Send the logs to Cypher before trying more." ;;
    *)    warn "VERDICT: could not determine OpenCL device state. Send the logs." ;;
esac

# ------------------------------------------ phase 3: build + correctness
cat > "$TEST_DIR/.inner-test.sh" <<'INNER_EOF'
#!/usr/bin/env bash
# Runs INSIDE the pi-gpu container. Arg 1: gpu verdict (gpu|cpu|none|unknown)
# Arg 2: skip-100k flag (1 to skip). Exit non-zero on any correctness failure.
set -uo pipefail
VERDICT="${1:-unknown}"
SKIP_100K="${2:-0}"
FAIL=0
cd "$HOME/pi-gpu-test" || exit 2

echo "== clone/update Pi-GPU-calculator =="
if [ -d Pi-GPU-calculator/.git ]; then
    git -C Pi-GPU-calculator pull --ff-only || echo "WARNING: git pull failed; using existing checkout."
else
    git clone https://github.com/Maisie-the-cat/Pi-GPU-calculator.git || { echo "ERROR: git clone failed."; exit 2; }
fi
cd Pi-GPU-calculator || exit 2
echo "HEAD: $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"

echo "== make deck =="
if ! make deck; then
    echo "ERROR: BUILD FAILED (make deck)."
    exit 2
fi
[ -x ./pi_gpu ] || { echo "ERROR: ./pi_gpu not produced by build."; exit 2; }

echo "== CPU baseline: 1000 digits =="
if ./pi_gpu --digits 1000 --output ../cpu-1000.txt --force; then
    PREFIX="$(head -c 20 ../cpu-1000.txt)"
    echo "CPU prefix: $PREFIX"
    if [ "$PREFIX" = "3.141592653589793238" ]; then
        echo "OK: CPU baseline prefix correct."
    else
        echo "ERROR: CPU baseline prefix WRONG (expected 3.141592653589793238)."
        FAIL=1
    fi
else
    echo "ERROR: CPU baseline run failed."
    FAIL=1
fi

if [ "$VERDICT" != "gpu" ]; then
    echo "Skipping GPU runs: verdict is '$VERDICT', not 'gpu'."
    exit "$FAIL"
fi

for d in 100 1000 10000; do
    echo "== $d digits: GPU (--gpu-required) vs CPU =="
    if RUSTICL_ENABLE=radeonsi ./pi_gpu --digits "$d" --gpu-required \
            --output "../gpu-$d.txt" --force > "../gpu-$d.stdout.txt" 2>&1; then
        cat "../gpu-$d.stdout.txt"
        if grep -qi '(CPU' "../gpu-$d.stdout.txt"; then
            echo "ERROR: program reports CPU device despite --gpu-required at $d digits."
            FAIL=1
        fi
    else
        cat "../gpu-$d.stdout.txt"
        echo "ERROR: GPU run FAILED at $d digits (see output above)."
        FAIL=1
        continue
    fi
    ./pi_gpu --digits "$d" --output "../cpu-$d.txt" --force --quiet \
        || { echo "ERROR: CPU run failed at $d digits."; FAIL=1; continue; }
    if cmp -s "../gpu-$d.txt" "../cpu-$d.txt"; then
        echo "MATCH: gpu == cpu at $d digits"
    else
        echo "ERROR: MISMATCH at $d digits -- GPU digits differ from CPU!"
        FAIL=1
    fi
done

if [ "$SKIP_100K" = "1" ]; then
    echo "Skipping 100k timing comparison (PI_GPU_SKIP_100K=1)."
else
    echo "== 100,000 digits timing (correctness first; GPU may be slower) =="
    START="$(date +%s%N)"
    ./pi_gpu --digits 100000 --output ../cpu-100k.txt --force --quiet
    CPU_RC=$?
    END="$(date +%s%N)"; CPU_MS=$(( (END - START) / 1000000 ))
    START="$(date +%s%N)"
    RUSTICL_ENABLE=radeonsi ./pi_gpu --digits 100000 --gpu-required \
        --output ../gpu-100k.txt --force
    GPU_RC=$?
    END="$(date +%s%N)"; GPU_MS=$(( (END - START) / 1000000 ))
    echo "CPU 100k: ${CPU_MS} ms (exit $CPU_RC)"
    echo "GPU 100k: ${GPU_MS} ms (exit $GPU_RC)"
    if [ "$CPU_RC" -ne 0 ] || [ "$GPU_RC" -ne 0 ]; then
        echo "ERROR: 100k run failed (cpu exit $CPU_RC, gpu exit $GPU_RC)."
        FAIL=1
    elif cmp -s ../cpu-100k.txt ../gpu-100k.txt; then
        echo "MATCH at 100k digits"
        sha256sum ../cpu-100k.txt ../gpu-100k.txt
    else
        echo "ERROR: MISMATCH at 100k digits!"
        sha256sum ../cpu-100k.txt ../gpu-100k.txt || true
        FAIL=1
    fi
fi

if [ "$FAIL" -ne 0 ]; then
    echo "RESULT: CORRECTNESS FAILURES ABOVE -- do not trust --gpu yet."
else
    echo "RESULT: all checks passed."
fi
exit "$FAIL"
INNER_EOF

log "Phase 3: build and correctness -> $TEST_DIR/phase3-build-test.log"
if distrobox enter "$CONTAINER" -- bash "$TEST_DIR/.inner-test.sh" \
        "$GPU_VERDICT" "${PI_GPU_SKIP_100K:-0}" 2>&1 \
        | tee "$TEST_DIR/phase3-build-test.log"; then
    log "Phase 3 done: no correctness failures."
else
    FAILURES=1
    warn "Phase 3 reported failures. See $TEST_DIR/phase3-build-test.log"
fi

# ------------------------------------------------------------------ summary
echo
echo "================ SUMMARY ================"
case "$GPU_VERDICT" in
    gpu)
        if [ "$FAILURES" -eq 0 ]; then
            echo "GPU device found AND --gpu-required digits matched CPU."
            echo "The OpenCL experiment is real on your Deck (via Distrobox/Rusticl)."
        else
            echo "GPU device found, but correctness/build failures occurred."
            echo "Do not trust --gpu yet; the logs show exactly where it failed."
        fi
        ;;
    cpu)
        echo "Only a CPU OpenCL device was found. Kernel may be validated,"
        echo "but there is no GPU acceleration via this route."
        ;;
    none)
        echo "No OpenCL platforms/devices found, even in the container."
        echo "No usable OpenCL GPU route found by this test."
        ;;
    *)
        echo "OpenCL device state could not be determined from clinfo output."
        ;;
esac
echo
echo "Logs to send to Cypher (paste or photo):"
echo "  $TEST_DIR/phase0-host.log"
echo "  $TEST_DIR/phase1-setup.log"
echo "  $TEST_DIR/phase2-clinfo.log"
echo "  $TEST_DIR/phase3-build-test.log"
echo
echo "Cleanup when you are done (NOT run automatically):"
echo "  distrobox stop $CONTAINER && distrobox rm $CONTAINER"
echo "  podman image prune -f    # optional, removes the Arch image"
echo "Logs/clone stay in $TEST_DIR until you delete them."
echo "========================================="
log "Finished."

exit "$FAILURES"
