# Usage

## Enabling the library

`system/controlDict`:

```
libs            (metalFoam);
```

## Selecting a solver

`system/fvSolution`, same as any built-in `lduMatrix::solver`:

```
solvers
{
    p
    {
        solver          metalPCG;
        preconditioner  none;      // Chebyshev-Jacobi is built in, see below
        tolerance       1e-06;
        relTol          0.05;
    }

    "(U|k|epsilon)"
    {
        solver          metalPBiCGStab;
        tolerance       1e-06;
        relTol          0.1;
    }
}
```

- **`metalPCG`** — symmetric matrices only (pressure equation on
  incompressible/pressure-based solvers). Constant-mode deflation,
  Chebyshev–Jacobi preconditioning.
- **`metalPBiCGStab`** — symmetric or asymmetric (momentum, scalar
  transport). Jacobi preconditioning only, no deflation.

Both read the standard `tolerance`/`relTol`/`maxIter`/`minIter` keys the
same way the built-in solvers do, and both report genuine FP64 initial
and final residuals in the log — directly comparable to `PCG`/`PBiCGStab`
output.

## The `metal { }` sub-dictionary

All keys are optional; defaults are chosen to be safe, not necessarily
fastest, for an arbitrary case.

```
p
{
    solver          metalPCG;
    tolerance       1e-06;
    relTol          0.05;

    metal
    {
        deflate            auto;   // on | off | auto
        chebyshevOrder     8;
        chebyshevRatio      30.0;
        maxRestarts         8;
        iterationsPerSync   1;
        profile             false;
        verbose             false;
    }
}
```

| Key | Default | Applies to | Meaning |
|---|---|---|---|
| `deflate` | `auto` | `metalPCG` only | `on` forces constant-mode deflation (see [Architecture](Architecture)); `off` disables it; `auto` enables it when the matrix looks quasi-singular (row sums `A·1 ≈ 0` for ≥90% of rows) — the case for a Neumann pressure equation pinned by `setReference`. Ignored for `metalPBiCGStab`. |
| `chebyshevOrder` | `8` | `metalPCG` only | Degree of the Chebyshev–Jacobi polynomial preconditioner. `1` is plain Jacobi. Higher orders converge in fewer outer iterations at the cost of more SpMVs per iteration — see the SpMV-equivalent discussion in [Benchmarks](Benchmarks-and-Validation). Forced to `1` for `metalPBiCGStab`. |
| `chebyshevRatio` | `30.0` | `metalPCG` only, when `chebyshevOrder > 1` | Estimated ratio between the spectrum's upper bound (computed via a Gershgorin pass every solve) and its lower bound, defining the polynomial's target interval. |
| `maxRestarts` | `8` | both | Maximum FP64 iterative-refinement restarts (GPU solve → CPU residual recompute → re-test → restart if needed). See the precision-strategy section in [Architecture](Architecture). |
| `iterationsPerSync` | `1` | `metalPCG` | GPU iterations batched into one command buffer before a CPU sync/residual check. `metalPBiCGStab` always syncs twice per iteration (needed to reproduce the built-in solver's mid-iteration `|sA|` exit test) regardless of this setting. |
| `profile` | `false` | both | Print a per-solve timing breakdown (FP64↔FP32 conversion, GPU time, CPU-side time) to the log. |
| `verbose` | `false` | both | Print a per-restart residual trace (`fp32ResSum`, `fp64Res`, inner iteration count) — the diagnostic that surfaces the FP32 precision floor described in [Limitations](Limitations). |

## Reading the log output

A converged solve looks like the built-in solvers, with `metalPCG`/
`metalPBiCGStab` as the printed solver name:

```
metalPCG:  Solving for p, Initial residual = 0.192687519718, Final residual = 5.57082287963e-07, No Iterations 931
```

With `verbose true`, each restart additionally prints its FP32 inner
residual against the true FP64 residual — useful for diagnosing whether
a difficult case is approaching the precision floor (see
[Limitations](Limitations)):

```
metalPCG restart 0: inner=51 fp32ResSum=2.83e-06 fp64Res=1.272 (stagnated)
```

## Tuning notes

- **Small meshes (below ~7,000 cells):** the CPU solver will be faster.
  There's no tunable that fixes this — it's fixed per-iteration sync
  overhead, not an algorithm inefficiency. See the crossover analysis in
  [Benchmarks and Validation](Benchmarks-and-Validation).
- **If a case fails to converge on a very fine pressure mesh** (order
  10⁶ cells and up), check `verbose` output for a large gap between
  `fp32ResSum` and `fp64Res` that doesn't close across restarts — that's
  the FP32 precision floor, not a configuration problem, and the honest
  answer is to fall back to CPU `GAMG` for that case.
- **Momentum/scalar transport:** `metalPBiCGStab` is correct but
  typically *slower* than CPU on well-conditioned, fast-converging
  matrices (see the momentum benchmark) — it's most likely to help on
  large, slowly-converging asymmetric systems, not the ~15-iteration
  case typical of a transient momentum equation.
