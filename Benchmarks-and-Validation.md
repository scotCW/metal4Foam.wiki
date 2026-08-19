# Benchmarks and Validation

**Hardware:** Apple M3 Pro (11-core CPU, 14-core GPU), 36 GB unified memory
**Toolchain:** macOS 15.7.7, OpenFOAM-v2506, `darwin64ClangDPInt32Opt` —
confirmed native arm64 (no Rosetta) via `file` on the built binaries.

**Case:** `incompressible/icoFoam/cavity`, serial. Mesh refined from
20×20 to 1200×1200; `deltaT` scaled to hold Courant number and `nu`
scaled to hold the diffusion number, so every mesh size is a stable
case for every solver being compared. Timings are OpenFOAM's own
`profiling` output for `fvMatrix::solve.p` / `.U`, which isolates the
linear solve from discretisation and I/O.

The full report, including raw traces, lives in
[BENCHMARK.md](https://github.com/scotCW/metal4Foam/blob/master/BENCHMARK.md)
in the main repo. This page is the condensed version.

---

## Correctness validation

### `metalPCG` vs built-in `PCG` (cavity 20×20, 100 steps, t = 0.5)

| Comparison | p relMax | Uₓ relMax | U_y relMax |
|---|---|---|---|
| metalPCG vs PCG + DIC (tutorial default) | 1.78e-06 | 3.50e-07 | 8.03e-07 |
| metalPCG vs PCG + diagonal | 1.78e-06 | 3.50e-07 | 8.03e-07 |
| *CPU-vs-CPU floor* (DIC vs diagonal) | *4.89e-08* | *2.10e-08* | *6.85e-08* |

Agreement is ~2e-6 relative — essentially the per-solve convergence
tolerance itself (`tolerance 1e-6`, `relTol 0.05`), not FP32 error. The
control row matters: two *CPU* solvers differing only in preconditioner
already disagree by ~5e-8, so metal4Foam sits ~35x above that floor but
three orders of magnitude below anything physically meaningful.

### `metalPBiCGStab` vs built-in `PBiCGStab` (momentum, 200×200)

Matches **iteration-for-iteration**:

| Solve | CPU `diagonalPBiCGStab` | `metalPBiCGStab` |
|---|---|---|
| Uₓ #1 | final 7.02e-06, **17 iters** | final 7.24e-06, **17 iters** |
| Uₓ #2 | final 9.596e-06, **15 iters** | final 9.594e-06, **15 iters** |
| Uₓ #3 | final 6.164e-06, **14 iters** | final 6.174e-06, **14 iters** |

Final fields (t = 0.01) agree to 6.9e-08–9.4e-08 — at the CPU-vs-CPU
noise floor.

---

## Performance: pressure solve, per call

`fvMatrix::solve.p`, 20 time steps (40 pressure solves):

| Mesh | Cells | CPU PCG+DIC | CPU PCG+diag | **metalPCG** | vs DIC |
|---|---:|---:|---:|---:|---:|
| 20² | 400 | 0.066 ms | — | 1.109 ms | 0.06x (**16.8x slower**) |
| 50² | 2,500 | 2.08 ms | — | 5.84 ms | 0.36x (2.8x slower) |
| 70² | 4,900 | 6.43 ms | — | 8.33 ms | 0.77x (1.3x slower) |
| 100² | 10,000 | 20.5 ms | 32.2 ms | **11.6 ms** | **1.76x faster** |
| 200² | 40,000 | 174 ms | 268 ms | **34.4 ms** | **5.05x faster** |
| 400² | 160,000 | 1,501 ms | *diverged* | **250 ms** | **6.01x faster** |
| 800² | 640,000 | 10,508 ms | *unconverged* | **1,788 ms** | **5.88x faster** |
| 1200² | 1,440,000 | *no convergence* | *no convergence* | *no convergence* | — |

### The crossover is ~7,000 cells

Below roughly 5,000 cells the GPU is **slower** — at 400 cells, almost
17x slower. This isn't a bug, it's the expected shape of the problem:
every Krylov iteration ends in a `waitUntilCompleted` so the CPU can
test convergence, and that round-trip costs ~0.1–0.3 ms regardless of
mesh size. At 400 cells, a CPU PCG iteration itself costs microseconds
— the sync *is* the runtime. The GPU only wins once there's enough
arithmetic per iteration to hide that sync, measured between 4,900
cells (still 1.3x slower) and 10,000 cells (1.76x faster).

Speedup then saturates near **6x** rather than climbing further, which
fits a **bandwidth-bound** problem on a **shared memory bus**: the GPU
can pull more bandwidth than a single CPU core, but not without limit,
and both share the same 36 GB pool. That's the flip side of the
unified-memory advantage — no transfer cost, but no independent memory
bandwidth either.

### Iteration counts need a caveat

| Mesh | DIC | diagonal | metalPCG |
|---|---:|---:|---:|
| 100² | 4,915 | 16,843 | 1,851 |
| 200² | 10,298 | 34,131 | 4,240 |
| 400² | 21,585 | *maxIter* | 11,599 |
| 800² | 37,310 | *40,000 (maxIter)* | 20,230 |

metalPCG's iteration count looks better than DIC's, but **one metalPCG
iteration is not one DIC iteration** — with `chebyshevOrder 8`, each
iteration performs 8 SpMVs. In SpMV-equivalent terms metalPCG does
roughly 3x more arithmetic than DIC at 100² and still wins on wall
clock, because that arithmetic is parallel and needs no extra syncs.
Against DIC, wall time is the fair comparison, not iteration count.

The like-for-like *preconditioner* comparison is the diagonal column
(same Jacobi-class preconditioning on both sides): metalPCG is **2.8x
faster at 100², 7.8x at 200²** — and converges at 400²/800² where CPU
diagonal-PCG does not.

## Momentum (asymmetric) — the GPU loses here

Cavity 200² (40k cells), `fvMatrix::solve.U`:

| Solver | per call | |
|---|---:|---|
| CPU `PBiCGStab` + diagonal | 11.16 ms | |
| `metalPBiCGStab` | 13.75 ms | **1.23x slower** |

Momentum matrices converge in ~15 iterations because the transient
term makes them strongly diagonally dominant. `metalPBiCGStab` needs
*two* CPU syncs per iteration to reproduce the built-in solver's
mid-iteration exit test, so ~30 syncs of overhead sit on top of very
little arithmetic. The solver is correct (see validation above) — its
value is large, slowly-converging asymmetric systems, not a typical
momentum equation.

---

## Where it fails, and why

### FP32 precision floor at ~1.4M cells

At 1200² the solver does not converge. The `verbose` trace makes the
cause unambiguous:

```
metalPCG restart 0: inner=51 fp32ResSum=2.83e-06 fp64Res=1.272 (stagnated)
metalPCG restart 1: inner=51 fp32ResSum=3.24e-06 fp64Res=1.460 (stagnated)
```

The GPU reports its own residual as ~3e-6 while the true FP64 residual
is ~1.2 — the FP32 recurrence has decoupled from reality. At 1.44M
cells the converged per-cell residual is around 1e-13, while the
individual SpMV terms being summed are around 1e-6: recovering a
result seven orders below the magnitude of its own operands consumes
FP32's entire ~7-digit budget, so the SpMV returns noise. Outer FP64
refinement can't rescue this, because every restart hits the same wall
on the freshly computed residual. This is an architectural floor, not
a tunable bug — see [Limitations](Limitations) for what would actually
fix it.

**Not a case where the CPU quietly wins:** at 1200² CPU PCG+DIC also
fails to converge (`Final residual 0.2548` after 1,000 iterations),
and CPU diagonal-PCG diverges outright to `7.19`. At this mesh size the
honest answer for all three solvers is GAMG — deliberately out of
scope for this plugin (see [Limitations](Limitations)).

### Partial under-convergence at 640k cells

At 800² some intermediate `p` solves stop above their `relTol` target
— early symptoms of the same FP32 floor. The `pFinal` solves still
reach tolerance (3.4e-06, 5.6e-07) and the time-step continuity error
is **2.9e-11**, so the solution stays sound — but 640k cells is
clearly the practical edge for this architecture.

## Reproducing these numbers

```bash
source /Volumes/OpenFOAM/of-env.sh
cd metal4Foam && ./Allwmake
cd benchmark
./run_all.sh                              # full sweep
./run_case.sh 200 metal 20 mycase         # single case
./compare_fields.py runs/A runs/B 0.5 p U # field comparison
```
