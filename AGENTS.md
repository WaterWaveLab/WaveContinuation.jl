<!-- Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org) -->

# Guide for software agents using WaveContinuation.jl

This guide explains how an autonomous software agent builds, solves, verifies, and troubleshoots one-parameter continuation problems using `WaveContinuation.jl` without relying on visual plots. Every routine returns structured named results, checks dimensional and algebraic compatibility explicitly, and preserves the element type of the supplied state and parameter (`Float32`, `Float64`, `Double64`, and `BigFloat`).

## Scope boundary and dependencies

Use `WaveContinuation.jl` strictly for one-parameter algebraic continuation `Φ(u, p) = 0`, bordered linear solves, fold and simple branch-point location, branch switching, asymptotic-numerical Taylor/Padé continuation, continuous symmetry freezing, conservative unfolding, and operator deflation. Core runtime dependencies are restricted to `WaterWaveBase` and `LinearAlgebra`. Time-periodic orbit boundary-value collocation, codimension-two normal forms, and multi-parameter continuation manifolds are out of scope for `WaveContinuation.jl`.

## Canonical workflow

Construct a `ZeroProblem` from a residual callback `(u, p) -> Vector` (optionally with `jacobian = (u, p) -> (A, b)`, `jvp = (u, p, vu, vp) -> w`, `adjoint_jvp = (u, p, w) -> (adj_u, adj_p)`, or `problem_factory = p -> wave_problem`). Check the COCO staged dimension balance with `problem_dimension(prob, u0, p0)` before launching continuation: `expected_dimension` must equal `1`. Choose `PALC` for general nonlinear PDEs, matrix-free `KrylovBordered` solves, or COCO `:boundary`, `:terminal`, and `:special` monitor events; choose `ANM` whenever the residual accepts generic Julia `Number` elements (`ContinuationJet`) and matrix factorizations dominate runtime.

```julia
using WaveContinuation

prob = ZeroProblem(
    (u, p) -> [u[1]^2 - p];
    jacobian = (u, p) -> (reshape([2u[1]], 1, 1), [-1.0]),
)
@assert problem_dimension(prob, [1.0], 1.0).expected_dimension == 1
br = continue_branch(prob, [1.0], 1.0,
                     PALC(; step = 0.25, max_steps = 20, direction = -1))
lp = only(folds(br))
@assert lp.converged && lp.diagnostics.is_quadratic_fold && abs(lp.point.parameter) < 1e-12
```

## Exact field contracts and error semantics

Inspect these exact return structures rather than guessing field names. A `WaveBranch` is indexable (`br[i]`, `length(br)`, `states(br)`, `parameters(br)`, `monitor_values(br, :name)`, `special_points(br; kind = ...)`, `folds(br)`, `branch_points(br)`) and stores `status` (`:max_steps`, `:boundary`, `:terminal`, `:max_arclength`, `:corrector_failed`, `:tangent_failed`, or `:max_arcs`), `factorizations`, `linear_solves`, `residual_evals`, `arcs`, and `metadata`. Each `BranchPoint` exposes `state`, `parameter`, `tangent_state`, `tangent_param`, `arclength`, `monitors`, `residual_norm`, `condition_estimate`, `precision_verdict`, `event`, and `valid`.

A `BorderedSolveResult` returned by `bordered_solve` or `singular_core_solve` exposes `x`, `y`, `residual_x`, `residual_y`, `backward_error`, `converged`, `iterations`, `method`, and `used_fallback`. Always check `res.converged` before accepting a linear solve; `BEMBordered()` checks the Rigal–Gaches backward error automatically and falls back to `DirectBordered()` when cancellation occurs near a fold. For matrix-free `KrylovBordered`, keep `atol = nothing` (zero absolute tolerance) when `newton_tol` is tight so GMRES scales its stopping test by `rtol * ‖b‖₂`.

A `SpecialPoint` has the seven fields `kind`, `point`, `bracket`, `residual`, `converged`, `label`, and `diagnostics`. Both `locate_fold` and online fold detection verify quadratic fold nondegeneracy in `lp.diagnostics.is_quadratic_fold` (while `locate_branch_point` records `bp.diagnostics.is_simple_bp` and `bp.diagnostics.discriminant`), because degenerate inflections (`u³ − p = 0`), isolated zeros (`u² + p² = 0`), and tangent branches (`u² − p⁴ = 0`) can converge with zero residual while failing nondegeneracy. Call `branch_directions(bp)` to retrieve `(; incoming, secondary, all, discriminant, quadratic_residuals)` and pass `direction = :both`, `:plus`, or `:minus` to `switch_branch`.

An `ANMArc` returned by `compute_anm_arc` exposes `u_coeffs`, `p_coeffs`, `a_max`, `a_end`, `order`, `use_pade`, `pade_d`, `pade_poles`, `nearest_pole`, `first_real_pole`, and `endpoint_residual`. The function `vector_pade(u_coeffs, p_coeffs)` requires at least three positive-order coefficient vectors (allowing the final vector to lie in the span of the earlier orthonormal basis, which makes the rational approximation exact through degree `P`) and returns `(; d, d_prev, order, poles, nearest_pole, first_real_pole, valid)`; always check `fit.valid`.

For deflation, `deflation_factor(op, u)` returns `(; m, log_m, grad_log_m, min_distance, at_pole)`, `deflated_residual(prob, u, p, op)` returns `(; raw, deflated, factor)`, `deflated_newton` returns `(; converged, state, raw_residual, deflated_residual, iterations, min_distance, status)`, and `deflated_continuation` returns `(; parameters, solutions, counts, total_discovered)` (where `total_discovered` counts all additional roots uncovered during Pass-2 discovery searches across all parameter slices beyond roots continued in Pass 1).

## Monitoring, symmetries, and tutorials

Use `MonitorFunction(:name, (u, p) -> val; derivative = ..., active = true, target = ..., event = :none | :boundary | :terminal | :special, levels = [...])`. Remember the COCO distinction: `:boundary` locates the exact level crossing and terminates, `:terminal` stops immediately without refining and marks `br[end].valid == false`, and `:special` locates the crossing and continues. For symmetry freezing, import any continuous symmetry tag from `WaterWaveBase` (`Translation1D()`, `Translation2D()`, `PhaseRotation()`, or `GalileanBoost()`), build `SymmetryFreezer((Translation1D(),), ref; generators = (gen,))` or `SymmetryFreezer((PhaseRotation(),), ref; generators = (gen,))` (keeping the trailing comma for a one-tuple), wrap the problem with `prob_frozen = freeze_symmetry(prob, freezer)`, inspect `symmetry_slice_matrix(prob_frozen, u_aug, p)` on the augmented state `u_aug = vcat(v0, c0)`, and verify `abs(alpha) < 1e-12` for artificial parameters added by `HamiltonianUnfolding`. For complete assertion-checked workflows, read the built plain-text reading list in `docs/build/llms.txt` and `docs/build/*.md` or run the four tutorials under `docs/examples/` (`tut_folds.jl`, `tut_anm.jl`, `tut_branching.jl`, `tut_waves.jl`).
