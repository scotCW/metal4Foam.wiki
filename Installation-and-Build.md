# Installation and Build

## Requirements

- **Apple Silicon Mac**, macOS with Xcode command-line tools installed.
  `-framework Metal` only resolves on macOS, and Metal itself only runs
  on Apple GPUs.
- An **OpenFOAM-v25xx build**, native arm64 (`darwin64Clang*`), built with
  `WM_PRECISION_OPTION=DP` (double precision — the default) and
  `WM_LABEL_SIZE=32`.
- The **offline Metal toolchain** (`xcodebuild -downloadComponent
  MetalToolchain`) is optional. Without it, the compute kernels are
  compiled at runtime from embedded source instead of being pre-baked
  into a `.metallib` — slightly slower first-solve latency, otherwise
  no functional difference.

### A note on the case-sensitive volume

OpenFOAM's own documentation recommends building on a **case-sensitive
APFS volume** on macOS — the default Mac filesystem is case-insensitive,
and OpenFOAM's source tree relies on filename case distinctions in a few
places. If you don't already have one:

```bash
hdiutil create -type SPARSE -fs 'Case-sensitive APFS' \
  -volname OpenFOAM -size 60g OpenFOAM.sparseimage
hdiutil attach OpenFOAM.sparseimage
```

This mounts at `/Volumes/OpenFOAM` by default.

## Building OpenFOAM

If you don't already have an OpenFOAM-v2506 (or newer v25xx) install:

```bash
cd /Volumes/OpenFOAM
curl -fSL -o OpenFOAM-v2506.tgz https://dl.openfoam.com/source/v2506/OpenFOAM-v2506.tgz
tar xzf OpenFOAM-v2506.tgz

export WM_COMPILER=Clang
export WM_MPLIB=SYSTEMOPENMPI   # or your preferred MPI
export WM_COMPILE_OPTION=Opt
source OpenFOAM-v2506/etc/bashrc

cd "$WM_PROJECT_DIR"
./Allwmake -j -s -l
```

This resolves to the `darwin64ClangDPInt32Opt` platform — confirm with
`file` on a resulting binary that it's genuinely arm64, not built under
Rosetta:

```
$ file platforms/darwin64ClangDPInt32Opt/bin/icoFoam
platforms/darwin64ClangDPInt32Opt/bin/icoFoam: Mach-O 64-bit executable arm64
```

## Building metal4Foam

With the OpenFOAM environment sourced:

```bash
git clone https://github.com/scotCW/metal4Foam.git
cd metal4Foam
./Allwmake
```

`Allwmake` does three things, in order (patterned on petsc4Foam's own
build script):

1. Embeds `src/metal4Foam/shaders/metalFoamKernels.metal` into a
   generated header (`metalFoamKernelsMSL.H`) as the runtime-compile
   fallback.
2. If the offline Metal toolchain is present, pre-compiles the same
   source to `$FOAM_USER_LIBBIN/metalFoamKernels.metallib` via
   `xcrun -sdk macosx metal` + `metallib` — `wmake` has no native rule
   for `.metal` files, so this is a manual pre-build step.
3. Runs `wmake libso`, producing `$FOAM_USER_LIBBIN/libmetalFoam.dylib`.

metal-cpp (Apple's official header-only C++ Metal bindings) is vendored
under `thirdParty/metal-cpp` — no separate download needed, and no
Objective-C++ appears anywhere in the plugin. The Metal backend is a
single plain C++17 translation unit; no OpenFOAM translation unit ever
includes a Metal header (pimpl pattern).

## Enabling the plugin

Add to `system/controlDict`:

```
libs            (metalFoam);
```

Then select a solver in `system/fvSolution` — see [Usage](Usage) for the
full option set.

## Repository layout

```
metal4Foam/
├── Allwmake                          # embeds MSL, builds metallib + libso
├── src/metal4Foam/
│   ├── Make/{files,options}          # wmake integration (petsc4Foam pattern)
│   ├── solvers/metalFoamSolver.[CH]  # FP64 wrapper + refinement driver
│   ├── solvers/metalPCG.[CH]         # symmetric solver registration
│   ├── solvers/metalPBiCGStab.[CH]   # asymmetric solver registration
│   ├── backend/metalFoamBackend.[CH] # all Metal code (metal-cpp, pimpl)
│   └── shaders/metalFoamKernels.metal
├── thirdParty/metal-cpp/             # vendored Apple metal-cpp
└── benchmark/                        # cavity validation + benchmark harness
```
