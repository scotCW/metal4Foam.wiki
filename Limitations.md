# Limitations

An honest accounting of scope boundaries — measured where possible,
flagged clearly where not.

## Serial only

Coupled interfaces (processor, cyclic, AMI) raise a fatal error with a
clear message rather than silently producing wrong answers. petsc4Foam
bakes processor couplings into off-diagonal matrix entries; the same
approach would extend here, but multi-GPU/MPI parallelism is out of
scope for this plugin.

## Jacobi-class preconditioning only

DIC/DILU are inherently sequential triangular sweeps that don't map to
GPU threads. `metalPCG`'s Chebyshev–Jacobi preconditioner (see
[Architecture](Architecture)) closes most of the resulting gap — see
the diagonal-preconditioner comparison in
[Benchmarks and Validation](Benchmarks-and-Validation) — but expect
somewhat more iterations than DIC-preconditioned CPU `PCG` for a given
problem.

## No GAMG equivalent

Deliberately out of scope. Algebraic multigrid — setup phase,
coarsening, multiple grid levels — is a large, separate piece of
numerical software; porting it to Metal is a multi-month project on its
own, not an extension of this plugin. For cases where only multigrid
converges acceptably, use CPU `GAMG`. The benchmarks show this boundary
is real: it arrives around 1M cells, where even the CPU solvers this
plugin was validated against stop converging (see below).

## The FP32 precision floor (~1.4M cells)

At very fine meshes (1200² / 1.44M cells in the cavity benchmark), the
inner FP32 solve decouples from the true FP64 residual and stalls —
see the full diagnosis in
[Benchmarks and Validation](Benchmarks-and-Validation#fp32-precision-floor-at-14m-cells).
In short: the converged per-cell residual (~1e-13) sits seven orders of
magnitude below the individual SpMV terms being summed (~1e-6), which
exceeds FP32's ~7-digit precision budget. Outer FP64 iterative
refinement cannot rescue this, because every restart hits the same
wall on the freshly computed residual.

This is a floor of the FP32-inner-solve architecture, not a
configuration problem. Metal has no FP64 in shaders, so the real fixes
would be:

- FP32 with compensated (Kahan/two-sum) accumulation in the SpMV, or
- a mixed-precision formulation that keeps the residual well-scaled
  throughout.

Both are substantial work and neither has been attempted. Note that at
this mesh size the CPU solvers this plugin was validated against *also*
fail to converge — see the benchmark report for the exact numbers — so
this isn't a case where staying on CPU quietly avoids the problem; the
honest answer at this scale, for any of these solvers, is GAMG.

Some intermediate solves show early symptoms of this at 800² / 640k
cells (some solves stop above their `relTol` target), though the
overall solution stays sound there (time-step continuity error
2.9e-11). Treat 640k cells as the practical edge for reliable
convergence, and 1.4M cells as the point where it definitely fails.

## Not validated for topology-changing meshes

The addressing cache keys on array identity. A topology change triggers
a cache rebuild, but this code path is untested — treat adaptive mesh
refinement or other topology-changing workflows as unverified rather
than assumed-broken or assumed-working.

## What *is* validated

To be clear about what these limitations don't cover: correctness on
fixed-topology serial meshes from small (400 cells) up through 640k
cells is measured and validated against the built-in CPU solvers — see
[Benchmarks and Validation](Benchmarks-and-Validation) for the actual
comparison numbers, not just "it runs."
