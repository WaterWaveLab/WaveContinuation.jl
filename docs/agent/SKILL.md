---
name: wave-continuation
description: Continue branches of steady nonlinear waves and equilibria in Julia with WaveContinuation, locate folds and bifurcations, discover disconnected branches, and verify invariants.
---
<!-- Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org) -->

# Continue and verify wave branches

Use Julia 1.10 or later with `WaveContinuation` installed (see [README.md](../../README.md)). Consult the [built plain-text reading list](../build/llms.txt), the [built Markdown tutorials](../build/tutorial-folds.md), the [worked programs](../examples), the [numerical checks](../../VALIDATION.md), and the [mathematical manual](../manual/manual.typ) (or the online pages at `https://waterwavelab.org/docs/WaveContinuation/`).

## Build a staged problem and cross a fold

Wrap a residual `F(u, p)` (and optional analytical Jacobian returning `(F_u, F_p)`) in `ZeroProblem`. Attach scalar quantities with `add_monitor`, pin a monitor with `fix_monitor`, or free an inactive monitor with `activate_monitor`. Choose `PALC()` for adaptive predictor–corrector continuation or `ANM()` for high-order Taylor and vector Padé arcs.

```julia
using WaveContinuation
prob = ZeroProblem(
    (u, p) -> [u[1]^3 - u[1] - p];
    jacobian = (u, p) -> (reshape([3 * u[1]^2 - 1], 1, 1), [-1.0]),
)
br = continue_branch(
    prob, [1.3], 1.3^3 - 1.3,
    ANM(; order = 20, tol = 1e-8, max_arcs = 16, direction = -1,
        parameter_bounds = (-1.5, 1.5)),
)
@assert length(folds(br)) == 2
```

Use the default `BEMBordered()` linear solver whenever a branch approaches a fold or runs in `Float32`; `BEDBordered()` and `BECBordered()` lose digits when the core state matrix becomes nearly singular. For large matrix-free problems supply `jvp` and `KrylovBordered()` with a suitable preconditioner.

## Refine singularities and find disconnected branches

Refine a detected fold with `sp = locate_fold(prob, u, p; method = :minimal_bordered)` or `method = :moore_spence`, and inspect `sp.converged && sp.diagnostics.is_quadratic_fold`. Refine a simple branch point with `bp = locate_branch_point(prob, u, p; incoming_tangent = (t_u, t_p))` and verify `bp.converged && bp.diagnostics.is_simple_bp`. Compute the two tangent lines via `branch_directions(bp)` (taking only `bp`), and jump onto the secondary family with `switch_branch(prob, bp, PALC())`. Reject any candidate whose projected Hessian discriminant `bp.diagnostics.discriminant` is nonpositive.

To search for branches disconnected from the primary family (such as isolas or multi-crest solitary waves), call `deflated_continuation(prob, seeds, p_grid; power = 2, shift = 1.0)` (seeds first as a vector of state vectors, parameter grid second) or refine a single parameter slice with `deflated_newton(prob, u0, p, known_roots)`. Pass discrete symmetries via `symmetry_maps` to prevent redundant rediscovery of reflected solutions.

## Freeze symmetries, unfold invariants and verify waves

For translation-invariant or rotation-invariant equations, import the continuous symmetry tag from `WaterWaveBase` (`Translation1D()`, `Translation2D()`, `PhaseRotation()`, or `GalileanBoost()`), construct a `SymmetryFreezer` using the moving-frame convention `F(v, p) - c T(v) = 0` with a tuple of generators (such as `generators = (v -> -dx * v,)` for `Translation1D()` or `generators = (v -> [-v[2], v[1]],)` for `PhaseRotation()`), wrap the problem with `frozen = freeze_symmetry(prob, freezer)`, and verify that `symmetry_slice_matrix(frozen, u_aug, p0)` is nonsingular on the augmented state `u_aug = vcat(v0, c0)`. For conservative equations with first integrals, add `HamiltonianUnfolding` via `unfold_hamiltonian` and monitor that the unfolding multiplier remains zero to solver tolerance.

Check computed water-wave families independently: verify the Bernoulli head spread across conformal grid points, confirm spectral tail decay, and test the differential variational law `dE = c dI` (periodic Stokes waves) or `dE = F d(I - Γ)` (solitary Euler waves) with `r = energy_momentum_ratio(br)` by checking both `r.dEdI` and `r.dEds .- parameters(br) .* r.dIds`. Repeat sensitive fold or cusp runs in `Double64` or `BigFloat` by forming initial states and parameters in the target floating-point type before calling `continue_branch`.
