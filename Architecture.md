# Architecture

## Unified memory: what it buys, honestly

Apple Silicon's CPU and GPU share physical RAM. The plugin allocates all
GPU buffers as `MTLResourceStorageModeShared`, so there is **no
PCIe-style host↔device copy anywhere** — the CUDA/HIP plugins
(petsc4Foam, amgx4Foam) must stage matrix coefficients and fields across
the PCIe bus every solve; here the "transfer" is an in-RAM conversion.

Two honest caveats:

1. **True zero-copy wrapping of OpenFOAM's arrays isn't possible.**
   `newBufferWithBytesNoCopy` requires page-aligned, page-multiple
   allocations; OpenFOAM's `List<scalar>` storage is ordinary malloc
   memory. Data lands in shared buffers via one memcpy-speed pass.
2. **Metal has no FP64.** OpenFOAM's default build is double precision;
   MSL supports only float/half. The per-solve "conversion" is a fused
   FP64→FP32 precision conversion (Accelerate/vDSP `vDSP_vdpsp`, runs at
   memory bandwidth) — this is also why the solver needs iterative
   refinement (below). Measured cost: 2.7 ms at 1.44M cells, well under
   0.1% of solve time.

## The matrix never leaves LDU format

OpenFOAM's `lduMatrix` stores coefficients as `diag`/`upper`/`lower`
arrays with face-based `owner`/`neighbour` addressing — not CSR. Instead
of converting to CSR every solve (the natural approach for cuSPARSE or
PETSc, and a real recurring cost there), the SpMV kernel here consumes
the LDU layout directly, one thread per row:

```
y[i] = diag[i]*x[i]
     + sum over owned faces  f in [ownerStart[i], ownerStart[i+1]) : upper[f]*x[upp[f]]
     + sum over losort faces k in [losortStart[i], losortStart[i+1)): lower[losort[k]]*x[low[losort[k]]]
```

`ownerStartAddr()` / `losortAddr()` / `losortStartAddr()` are maintained
by `lduAddressing` itself and are static per mesh, so the *entire*
per-solve matrix update is three contiguous conversions (diag, upper,
lower) — no scatter, no column sorting, no structure rebuild. The
addressing arrays are uploaded once and cached per `(mesh, field)`.

## Why not MPS?

`MPSMatrixVectorMultiplication` is a *dense* GEMV — unusable for a
sparse CFD matrix (an N² dense operand at N ~ 10⁶ would be roughly
4 TB). MPS has no general sparse CSR/LDU SpMV primitive, and its
reduction primitives (`MPSNNReduce*`) target image/NN tensor layouts,
not flat FP32 vectors feeding a Krylov update on the same command
buffer.

So the small set of kernels the solvers need — SpMV fused with a dot
product, preconditioner apply fused with a dot product, vector updates
fused with L1-norm partials, and a scalar-finalize pass — are custom
MSL. Dot products use the standard two-stage `simd_sum` reduction
(simdgroup partials → threadgroup partial per block → a single
finalize threadgroup that also computes α/β/ω **on the GPU**), so an
iteration needs no CPU round-trip just to move scalars.

## Precision strategy: FP32 inner, FP64 outer

Each solve works on the correction system `A·delta = r` with
`delta0 = 0`:

1. **CPU (FP64):** `r = b - A·psi`, `normFactor`, initial residual —
   exactly the built-in `PCG` code path.
2. **GPU (FP32):** Krylov iterations until the FP32 L1 residual hits
   the target, stagnates at FP32 precision, or hits `maxIter`. The
   backend tracks the **minimum-residual iterate** and returns that, so
   a restart can never make the solution worse.
3. **CPU (FP64):** `psi += delta`, recompute the true residual, re-test
   convergence with OpenFOAM's own criteria; restart the GPU solve on
   the fresh residual if needed (up to `maxRestarts`, default 8).

Reported initial/final residuals in the log are genuine FP64 quantities
— directly comparable to the built-in CPU solvers.

## The quasi-singular pressure matrix

This was the hard part, and the reason plain FP32 CG doesn't work
out-of-the-box for the pressure equation.

The incompressible pressure equation is a Neumann Poisson problem: the
matrix is singular up to `setReference`, which pins one cell. That
regularisation leaves one *weakly held* constant mode whose effective
eigenvalue shrinks as mesh size grows. Plain FP32 CG keeps re-exciting
that mode through roundoff and **stalls at a residual floor that grows
with mesh size** (measured: ~3e-3 relative at 100², ~3e-2 at 400²) —
and refinement restarts don't help, because every restart stalls the
same way on the fresh residual.

Three measures, all independently confirmed in
[Benchmarks and Validation](Benchmarks-and-Validation), fix this:

1. **Constant-mode deflation.** The solver computes row sums `u = A·1`
   (FP64). When almost every row has `u ≈ 0` (auto-detected — see
   `deflate` in [Usage](Usage)), the GPU receives the *exactly
   singular* operator (`diag0 = diag − u`), the inner RHS is projected
   to zero mean, and the constant mode is corrected outside in FP64:
   `psi += c` with `c = (u·r)/(u·u)` — an exact one-dimensional solve
   in the pinned direction.
2. **Chebyshev–Jacobi polynomial preconditioning** (`chebyshevOrder`,
   default 8; `1` = plain Jacobi). All recurrence constants are known
   at encode time, so the whole preconditioner application lands in the
   same command buffer: iterations drop roughly 8x with zero extra
   syncs, which also limits FP32 orthogonality loss. The spectral bound
   comes from a Gershgorin pass every solve (sign-aware, since
   `fvm::laplacian` produces negative diagonals).
3. **Hybrid polish.** The deflated operator can't zero the reference-cell
   defect it deliberately excludes, so once a deflated restart stops
   making progress, the solver hands the GPU the *exact* (non-deflated)
   operator for the final approach to tolerance.

## Command-buffer / sync structure

One command buffer per iteration for `metalPCG` (batchable via
`iterationsPerSync`), with all scalar dependencies (β, α, ω) resolved
by tiny on-GPU finalize kernels — the CPU only reads back the residual,
after `waitUntilCompleted`. That single sync per iteration (~0.1–0.3 ms)
is the dominant cost at small mesh sizes; see the crossover analysis in
[Benchmarks and Validation](Benchmarks-and-Validation).

`metalPBiCGStab` needs **two** syncs per iteration, to reproduce the
built-in solver's mid-iteration early-exit test on `|sA|`. That's the
direct cause of why it doesn't pay off on fast-converging momentum
matrices (see the momentum benchmark).

## FPE-trap coexistence

OpenFOAM traps `SIGFPE` (`FOAM_SIGFPE`, `-ftrapping-math`); Apple's AGX
driver raises floating-point exceptions internally during device
initialization and command submission — a naive integration crashes on
the very first solve. Every backend entry point installs an RAII guard
that swaps in the default FP environment and restores the caller's on
exit (per-thread state), so OpenFOAM's own trapping still protects the
CPU-side solver math without the GPU driver tripping it.

This has no equivalent in petsc4Foam or amgx4Foam — it's specific to
running a GPU driver stack under a process that already traps FPEs.
