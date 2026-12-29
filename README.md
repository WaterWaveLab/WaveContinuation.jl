<!-- Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org) -->

# WaveContinuation.jl

Numerical continuation, singularity location, branch switching, asymptotic-numerical path following, continuous symmetry freezing, conservative unfolding, and operator deflation for steady nonlinear water-wave and partial differential equation problems in Julia.

## Purpose and scope

Nonlinear steady-wave equations rarely yield global solution branches to naive parameter stepping: steep Stokes waves fold in speed after turning in energy, nonlocal Whitham waves fold in phase speed while approaching a cusped limiting profile, equivariant wave trains drift freely along continuous translation or phase-rotation symmetries, and multi-hump or solitary branches can detach into disconnected isolas. The library `WaveContinuation.jl` provides the Layer 0 one-parameter algebraic continuation core of the WaterWaveLab Julia ecosystem, depending only on `WaterWaveBase` and Julia's standard `LinearAlgebra` library.

Every problem enters as a residual map `Φ(u, p) = 0` inside `ZeroProblem` (from plain Julia functions or a `WaterWaveBase` problem factory) and can be composed in stages with active, inactive, boundary, terminal, and special monitors (`MonitorFunction`, `add_monitor`, `fix_monitor`, `activate_monitor`, `glue_problems`) following the staged-construction calculus of Dankowicz and Schilder (2013). Branches are traced either with predictor-corrector pseudo-arclength continuation (`PALC`, supporting fixed-plane and Moore–Penrose correctors and four adaptive step controllers following Keller 1986, Govaerts 2000, Allgower and Georg 2003, and Dankowicz and Schilder 2013) or with high-order asymptotic-numerical continuation (`ANM`, combining native generic-precision `ContinuationJet` Taylor arithmetic with one matrix factorization per curved arc and simultaneous `vector_pade` rational extensions following Cochelin 1994, Cochelin, Damil, and Potier-Ferry 1994, Elhage-Hussein, Potier-Ferry, and Damil 2000, and the corrected indicator of Vannucci et al. 1998).

Bordered linear systems use mixed block elimination (`BEMBordered`, covering one-border BEM and recursive wider-border BEMW with automatic rank-aware fallback following Govaerts 1991, Govaerts and Pryce 1993, and Govaerts 2000), direct and Doolittle or Crout elimination (`DirectBordered`, `BEDBordered`, `BECBordered`), or matrix-free right-preconditioned GMRES (`KrylovBordered` with `TwoLevelBorderedPreconditioner` following Saad and Schultz 1986 and Dijkstra et al. 2014). Simple folds (`locate_fold` via minimal bordered or Moore–Spence systems following Moore and Spence 1980 and Govaerts 2000) and simple branch points (`locate_branch_point`, `branch_directions`, `switch_branch` following Crandall and Rabinowitz 1971, Keller 1986, and Govaerts 2000) are located and switched cleanly. Continuous symmetries and conservative degeneracies are regularised with `SymmetryFreezer` (Beyn and Thümmler 2004; Beyn, Otten, and Rottmann-Matthes 2014) and `HamiltonianUnfolding` (Muñoz-Almaraz et al. 2003), while disconnected sheets and isolas are discovered automatically with `DeflationOperator`, `deflated_newton`, and `deflated_continuation` (Farrell, Birkisson, and Funke 2015; Farrell, Beentjes, and Birkisson 2016). All routines preserve generic floating-point precision across `Float32`, `Float64`, `Double64`, and arbitrary-precision `BigFloat`.

## Installation

Use Julia 1.10 or later. Run this command once from any folder to add the WaterWaveLab Julia registry and install `WaveContinuation`.

```sh
julia --project=@continuation -e '
  using Pkg
  Pkg.Registry.add("General")
  Pkg.Registry.add(Pkg.RegistrySpec(
      url="https://github.com/WaterWaveLab/WaterWaveRegistry.git"))
  Pkg.add("WaveContinuation")'
```

Start Julia with `julia --project=@continuation`. The [manual](https://waterwavelab.org/docs/WaveContinuation/manual.pdf) proves every algorithm and wave benchmark, and the [online pages](https://waterwavelab.org/docs/WaveContinuation/) provide searchable documentation, plain-text copies for AI agents, an eight-formulation model catalogue, and four progressive five-act tutorials.

## Quick start

Trace the S-curve `u³ − u − p = 0` across both turning points `p = ±2/(3√3) ≈ ±0.384900` using order-20 asymptotic-numerical continuation with native Taylor jets.

```julia
using WaveContinuation

scurve = ZeroProblem(
    (u, p) -> [u[1]^3 - u[1] - p];
    jacobian = (u, p) -> (reshape([3u[1]^2 - 1], 1, 1), [-1.0]),
)
br = continue_branch(
    scurve, [1.3], 1.3^3 - 1.3,
    ANM(; order = 20, tol = 1e-8, max_arcs = 16, direction = -1,
        parameter_bounds = (-1.5, 1.5)),
)
(folds = round.(sort([sp.point.parameter for sp in folds(br)]); digits = 6),
 factorizations = br.factorizations)
```

## Documentation, tutorials, and testing

The package ships synchronized human and agent documentation: a downloadable Typst mathematical manual (`docs/build/manual.pdf`, with complete proofs, literature corrections, and reproduced water-wave benchmarks), searchable online web pages with plain-text copies (`docs/build/*.md`), an eight-formulation model catalogue (`docs/models.json`), an agent guide ([AGENTS.md](AGENTS.md)), a machine-readable overview ([llms.txt](llms.txt)), and four progressive five-act assertion-checked tutorials (`docs/examples/tut_folds.jl`, `tut_anm.jl`, `tut_branching.jl`, and `tut_waves.jl`). Run `make test` for the full verification suite, `make tutorials` to execute all tutorials standalone, and `make measure docs check` to regenerate numerical tables, figures, web pages, and the PDF manual.

## Licensing and support

The package is released under the GNU Affero General Public License v3.0 only ([LICENSE](LICENSE)), with an optional commercial licence available for closed-source distribution ([COMMERCIAL.md](COMMERCIAL.md)). Voluntary support options are described in [SUPPORT.md](SUPPORT.md), citation metadata live in [CITATION.cff](CITATION.cff), and validation evidence is summarised in [VALIDATION.md](VALIDATION.md).
