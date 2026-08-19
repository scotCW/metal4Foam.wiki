# metal4Foam

A Metal-accelerated linear-solver plugin for OpenFOAM on Apple Silicon.

metal4Foam adds two GPU-backed solvers — `metalPCG` (symmetric) and
`metalPBiCGStab` (symmetric + asymmetric) — that register through
OpenFOAM's normal `lduMatrix::solver` run-time selection table, the same
mechanism [petsc4Foam](https://develop.openfoam.com/modules/external-solver)
and amgx4Foam use. **No OpenFOAM core files are modified.** You select a
solver by name in `fvSolution`, exactly like switching from `PCG` to `GAMG`:

```
p
{
    solver          metalPCG;
    tolerance       1e-06;
    relTol          0.05;
}
```

## Start here

| Page | What's in it |
|---|---|
| [Installation and Build](Installation-and-Build) | Requirements, building OpenFOAM + the plugin, repo layout |
| [Usage](Usage) | `fvSolution` keywords, the `metal { }` sub-dictionary, all tunables |
| [Architecture](Architecture) | How it actually works — unified memory, LDU-native kernels, the precision strategy, why MPS was rejected |
| [Benchmarks and Validation](Benchmarks-and-Validation) | Correctness checks against the built-in CPU solvers, measured performance including where the GPU loses |
| [Limitations](Limitations) | Scope boundaries, the FP32 precision floor, what's explicitly not supported |

## The honest one-line summary

Above roughly **7,000 cells**, `metalPCG` is **5–6x faster** than CPU
`PCG` on the pressure equation. Below that, GPU dispatch/sync overhead
makes it **slower** than the CPU — sometimes by 17x. The asymmetric
solver (`metalPBiCGStab`) is validated and correct but not worth using
for momentum, where CPU wins outright. Both are measured, not estimated
— see [Benchmarks and Validation](Benchmarks-and-Validation) for the full
numbers, including the mesh size where GPU precision itself breaks down.

## License

GPL-3.0-or-later — required by linking against OpenFOAM's own GPL-3
libraries and headers. See [LICENSE](https://github.com/scotCW/metal4Foam/blob/master/LICENSE)
in the main repo.
