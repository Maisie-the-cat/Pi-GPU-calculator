# Pi Calculator for Steam Deck (Chudnovsky + GMP, optional OpenCL)

Computes digits of π with the Chudnovsky algorithm and binary
splitting. The heavy multi-precision merge runs on the CPU with GMP
and OpenMP. An optional OpenCL path (`--gpu`) evaluates leaf terms
on a GPU/OpenCL device; it is experimental and is **not** claimed to
be faster than CPU leaf evaluation — leaf evaluation is trivial next
to the merge. The default CPU path is the verified reference.

> Historical note: earlier versions of this program contained
> correctness defects (kernel that did not compile, 64-bit overflow,
> wrong k=0 term, dropped signs and merge leftovers) and could not
> produce correct digits. This version is verified against known
> digits in `tests/` (100 / 1,000 / 10,000 digits, odd chunk sizes,
> checkpoint/resume, and the OpenCL leaf path where a device exists).

## Build

```bash
# Ubuntu / Debian
sudo apt-get install gcc libgmp-dev ocl-icd-opencl-dev
make            # portable -O3 build with OpenCL support
make deck       # Steam Deck tuned (-march=znver2)
make cpu        # CPU-only, no OpenCL headers/library needed
make test       # known-digit tests
make asan       # AddressSanitizer/UBSan build + tests
```

SteamOS note: the root filesystem is read-only by default and
packages installed with pacman do not persist across OS updates.
Build in a container (e.g. distrobox) or copy a prebuilt binary and
its libraries into your home directory. Check OpenCL devices with
`clinfo` (install `clinfo` separately); for Mesa/Rusticl you may need
`RUSTICL_ENABLE=radeonsi`.

## Steam Deck OpenCL test (Distrobox)

To test whether a Steam Deck exposes an OpenCL GPU device for the
experimental `--gpu` path — without disabling SteamOS read-only or
installing packages on the host — run the one-script Distrobox setup:

```bash
chmod +x scripts/setup-pi-gpu-distrobox.sh
./scripts/setup-pi-gpu-distrobox.sh
```

It creates/reuses an Arch Distrobox container (`pi-gpu`) with
Mesa/Rusticl, `clinfo`, GMP and build tools inside the container,
enumerates OpenCL devices (plain and with
`RUSTICL_ENABLE=radeonsi`), builds with `make deck`, and — only if a
GPU device is found — verifies `--gpu-required` output against the
CPU path at 100 / 1,000 / 10,000 digits. Logs are written to
`~/pi-gpu-test/`. It is safe to re-run. Clean up afterwards with
`distrobox stop pi-gpu && distrobox rm pi-gpu`.

> This script has not yet been run on a real Steam Deck; whether
> Rusticl exposes the Deck's GPU is exactly what it tests.

## Run

```bash
./pi_gpu --digits 10000                 # exact digit count
OMP_NUM_THREADS=8 ./pi_gpu --digits 1000000
./pi_gpu --digits 100000 --gpu          # experimental OpenCL leaves
./pi_gpu                                # auto-size from available RAM
./pi_gpu --help                         # all options
```

Options include `--threads`, `--output`, `--force` (overwrite /
exceed the conservative memory model), `--chunk-terms`,
`--mem-fraction`, and `--checkpoint PATH` with `--resume` for long
runs (progress is printed per chunk; Ctrl-C saves the checkpoint).

Output is `3.` followed by the requested decimal digits, 1000 per
line, written to `pi_<digits>_digits.txt` unless `--output` is given.
Existing output files are not overwritten without `--force`.

## How it works

1. **Binary splitting** over Chudnovsky terms in bounded chunks.
   Leaf k=0 is special-cased (P=Q=1, T=A); signs, including the
   alternating (−1)^k, are preserved throughout. Within a chunk,
   OpenMP tasks parallelise the merge tree; odd leftovers are always
   carried into the next reduction round.
2. **Optional OpenCL leaf evaluation** (`--gpu`): each work-item
   computes one leaf P(k)/Q(k)/T(k) exactly in 256-bit
   sign-magnitude multi-limb arithmetic. Results are converted with
   `mpz_import` and merged on the CPU. If no device/kernel works,
   it falls back to CPU with a warning (`--gpu-required` to fail
   instead). A CPU OpenCL device (e.g. POCL) validates the kernel
   but is not GPU acceleration, and the program says so.
3. **Final assembly**: π = 426880·√10005·Q / T (the range includes
   k=0, so T already contains the A term), computed with 20 guard
   digits that are trimmed before output. Phase timings include
   assembly, decimal conversion and file writing.

## Memory model

Auto-sizing uses a deliberately conservative model
(48 bytes/digit plus a 512 MB reserve, times `--mem-fraction`,
default 0.40 of available RAM) rather than a claim to fill RAM.
Explicit `--digits` above the model requires `--force`. Chunked
processing bounds the number of live leaf values; peak memory is
dominated by the merge integers and final assembly. On the Steam
Deck's unified memory, the OS, Steam client and GPU share the same
16 GB — leave headroom.

## Files

```
pi_gpu.c                  complete program (host + OpenCL kernel)
Makefile                  portable / deck / cpu / test / asan targets
tests/run_tests.sh        known-digit tests
tests/pi_reference_1000.txt  reference digits
scripts/setup-pi-gpu-distrobox.sh  Steam Deck Distrobox OpenCL test setup
.github/workflows/ci.yml  build + test + ASan in CI
```

## Licence

GPL-3.0-or-later. See `LICENSE`.
