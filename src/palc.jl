# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)

# Predictor–corrector pseudo-arclength continuation (PALC), fixed-plane and
# Moore–Penrose correctors, four literature step-size controllers (CONTENT,
# AUTO, Allgower–Georg, COCO 1D atlas), COCO Ch. 15 boundary/terminal/special
# events, and online LP / BP detection.

# ---------------------------------------------------------------------------
# Correctors
# ---------------------------------------------------------------------------

"""
    AbstractCorrector

Supertype for nonlinear Newton correctors in [`PALC`](@ref):
[`PseudoArclengthCorrector`](@ref) (fixed tangent hyperplane) and
[`MoorePenroseCorrector`](@ref) (minimum-norm Newton updates).

```jldoctest
julia> using WaveContinuation

julia> PseudoArclengthCorrector() isa AbstractCorrector
true
```
"""
abstract type AbstractCorrector end

"""
    PseudoArclengthCorrector()

Correct predicted points `(u_pred, p_pred)` on the fixed hyperplane orthogonal
to the base tangent `t_k` in the problem metric `W`:

```text
F(u, p) = 0,       ⟨t_k, (u − u_pred, p − p_pred)⟩_W = 0,
```

following [Keller (1986)](@cite:Keller1986), pp. 66–68, Eqs. (4.6)–(4.8), and
[Govaerts (2000)](@cite:Govaerts2000), p. 37, Eqs. (2.26)–(2.28).

```jldoctest
julia> using WaveContinuation

julia> PseudoArclengthCorrector() isa AbstractCorrector
true
```
"""
struct PseudoArclengthCorrector <: AbstractCorrector end

"""
    MoorePenroseCorrector()

Correct predicted points by taking the minimum-norm Newton step orthogonal to
the current local tangent at each iterate:

```text
Δz = d − v (⟨v, d⟩_W / ⟨v, v⟩_W),
```

computed with one factorization per linearization from `K v = (0, 1)` and
`K d = (−F, 0)`, following [Allgower and Georg (2003)](@cite:Allgower2003),
pp. 19–22, Algorithm 3.3.7, and [Govaerts (2000)](@cite:Govaerts2000),
pp. 38–40, Eqs. (2.30)–(2.35).

```jldoctest
julia> using WaveContinuation

julia> MoorePenroseCorrector() isa AbstractCorrector
true
```
"""
struct MoorePenroseCorrector <: AbstractCorrector end

# ---------------------------------------------------------------------------
# Step-size controllers
# ---------------------------------------------------------------------------

"""
    AbstractStepController

Supertype for adaptive arclength step controllers in [`PALC`](@ref):
[`ContentController`](@ref), [`AutoController`](@ref),
[`AllgowerGeorgController`](@ref), and [`CocoAtlasController`](@ref).

```jldoctest
julia> using WaveContinuation

julia> ContentController() isa AbstractStepController
true
```
"""
abstract type AbstractStepController end

"""
    ContentController(; growth = 1.3, shrink = 0.5, fast_iters = 3)

Adapt arclength steps using the CONTENT iteration-count rule of
[Govaerts (2000)](@cite:Govaerts2000), p. 41: multiply the step by `growth`
when correction converges within `fast_iters` Newton iterations, keep it
unchanged on slower convergence, and multiply by `shrink` on failure.

```jldoctest
julia> using WaveContinuation

julia> c = ContentController();

julia> (c.growth, c.shrink, c.fast_iters)
(1.3, 0.5, 3)
```
"""
struct ContentController{T<:Real} <: AbstractStepController
    growth::T
    shrink::T
    fast_iters::Int
    function ContentController(growth::Real, shrink::Real, fast_iters::Integer)
        _check_positive_weight("growth", growth)
        _check_positive_weight("shrink", shrink)
        growth >= 1 || throw(ArgumentError(lazy"Got growth = $growth. Require growth ⩾ 1."))
        0 < shrink < 1 || throw(ArgumentError(lazy"Got shrink = $shrink. Require 0 < shrink < 1."))
        fi = _check_positive_int("fast_iters", fast_iters)
        T = promote_type(typeof(growth), typeof(shrink))
        return new{T}(T(growth), T(shrink), fi)
    end
end
ContentController(; growth::Real = 1.3, shrink::Real = 0.5, fast_iters::Integer = 3) =
    ContentController(growth, shrink, fast_iters)

"""
    AutoController(; shrink = 0.5, max_growth = 2.0, safety = 0.1)

Adapt arclength steps using the AUTO correction-norm scaling rule of
[Govaerts (2000)](@cite:Govaerts2000), pp. 41–42, Eqs. (2.40)–(2.43),
halving on failure or growth and scaling accepted steps by
`(safety * tol / e_K)^(2^(1 − K))` where `K = max(3, N₀ − 1)`.

```jldoctest
julia> using WaveContinuation

julia> AutoController() isa AbstractStepController
true
```
"""
struct AutoController{T<:Real} <: AbstractStepController
    shrink::T
    max_growth::T
    safety::T
    function AutoController(shrink::Real, max_growth::Real, safety::Real)
        0 < shrink < 1 || throw(ArgumentError(lazy"Got shrink = $shrink. Require 0 < shrink < 1."))
        max_growth >= 1 || throw(ArgumentError(lazy"Got max_growth = $max_growth. Require max_growth ⩾ 1."))
        0 < safety < 1 || throw(ArgumentError(lazy"Got safety = $safety. Require 0 < safety < 1."))
        T = promote_type(typeof(shrink), typeof(max_growth), typeof(safety))
        return new{T}(T(shrink), T(max_growth), T(safety))
    end
end
AutoController(; shrink::Real = 0.5, max_growth::Real = 2.0, safety::Real = 0.1) =
    AutoController(shrink, max_growth, safety)

"""
    AllgowerGeorgController(; contraction_target = 0.25, distance_target = 0.1,
                            angle_target = 0.2)

Adapt arclength steps using the Euler–Newton contraction, predictor-distance,
and tangent-angle controller of
[Allgower and Georg (2003)](@cite:Allgower2003), pp. 45–49, Algorithm 6.1.10,
Eqs. (6.1.1)–(6.1.10). Rejects a step whose factor `f = max(√(κ/κ_t), √(δ/δ_t), α/α_t)`
reaches `2`.

```jldoctest
julia> using WaveContinuation

julia> AllgowerGeorgController() isa AbstractStepController
true
```
"""
struct AllgowerGeorgController{T<:Real} <: AbstractStepController
    contraction_target::T
    distance_target::T
    angle_target::T
    function AllgowerGeorgController(ct::Real, dt::Real, at::Real)
        _check_positive_weight("contraction_target", ct)
        _check_positive_weight("distance_target", dt)
        _check_positive_weight("angle_target", at)
        T = promote_type(typeof(ct), typeof(dt), typeof(at))
        return new{T}(T(ct), T(dt), T(at))
    end
end
AllgowerGeorgController(; contraction_target::Real = 0.25, distance_target::Real = 0.1,
                        angle_target::Real = 0.2) =
    AllgowerGeorgController(contraction_target, distance_target, angle_target)

"""
    CocoAtlasController(; theta = 0.5, growth = 1.1, shrink = 0.5,
                        max_angle = 10 * π / 180)

Adapt chart radii using the 1D COCO atlas controller and midpoint accelerated
predictor (`1/2 ⩽ theta ⩽ 1`) of
[Dankowicz and Schilder (2013)](@cite:Dankowicz2013), Chapter 12, pp. 328–331,
Eq. (12.15) and §12.2.2.

```jldoctest
julia> using WaveContinuation

julia> CocoAtlasController().theta
0.5
```
"""
struct CocoAtlasController{T<:Real} <: AbstractStepController
    theta::T
    growth::T
    shrink::T
    max_angle::T
    function CocoAtlasController(theta::Real, growth::Real, shrink::Real, max_angle::Real)
        _check_real_scalar("theta", theta)
        0 <= theta <= 1 || throw(ArgumentError(lazy"Got theta = $theta. Require 0 ⩽ theta ⩽ 1."))
        growth >= 1 || throw(ArgumentError(lazy"Got growth = $growth. Require growth ⩾ 1."))
        0 < shrink < 1 || throw(ArgumentError(lazy"Got shrink = $shrink. Require 0 < shrink < 1."))
        0 < max_angle < π / 2 || throw(ArgumentError(lazy"Got max_angle = $max_angle. Require 0 < max_angle < π/2."))
        T = promote_type(typeof(theta), typeof(growth), typeof(shrink), typeof(max_angle))
        return new{T}(T(theta), T(growth), T(shrink), T(max_angle))
    end
end
CocoAtlasController(; theta::Real = 0.5, growth::Real = 1.1, shrink::Real = 0.5,
                    max_angle::Real = 10 * π / 180) =
    CocoAtlasController(theta, growth, shrink, max_angle)

# ---------------------------------------------------------------------------
# PALC configuration
# ---------------------------------------------------------------------------

"""
    PALC(; step = 0.1, min_step = 1e-6, max_step = 0.5, max_steps = 100,
           direction = 1, corrector = PseudoArclengthCorrector(),
           controller = ContentController(), linear_solver = BEMBordered(),
           newton_tol = nothing, step_tol = nothing, max_newton = 12,
           max_angle = π / 3, polish_seed = true, detect_folds = true,
           detect_branch_points = false, parameter_bounds = nothing,
           max_arclength = Inf, precision_policy = PrecisionPolicy(; mode = :warn))

Configure one-parameter predictor–corrector pseudo-arclength continuation
combining [Keller (1986)](@cite:Keller1986),
[Govaerts (2000)](@cite:Govaerts2000),
[Allgower and Georg (2003)](@cite:Allgower2003), and
[Dankowicz and Schilder (2013)](@cite:Dankowicz2013).

Select any [`AbstractBorderedSolver`](@ref) (default [`BEMBordered`](@ref),
[`DirectBordered`](@ref), or matrix-free [`KrylovBordered`](@ref)),
[`AbstractCorrector`](@ref), and [`AbstractStepController`](@ref). Enable
`detect_folds = true` (default) to locate simple limit points (`:LP`) and
`detect_branch_points = true` to monitor the continuously transported
augmented determinant for simple branch points (`:BP`).

```jldoctest
julia> using WaveContinuation

julia> prob = ZeroProblem((u, p) -> [u[1]^2 - p]);

julia> br = continue_branch(prob, [0.5], 0.25, PALC(; step = 0.15, max_steps = 10, direction = -1));

julia> br[end].state[1] < 0 && !isempty(folds(br))
true
```
"""
struct PALC{ST, C<:AbstractCorrector, CTL<:AbstractStepController, LS<:AbstractBorderedSolver,
            NT, XT, PB, MA, PP<:PrecisionPolicy}
    step::ST
    min_step::ST
    max_step::ST
    max_steps::Int
    direction::Int
    corrector::C
    controller::CTL
    linear_solver::LS
    newton_tol::NT
    step_tol::XT
    max_newton::Int
    max_angle::ST
    polish_seed::Bool
    detect_folds::Bool
    detect_branch_points::Bool
    parameter_bounds::PB
    max_arclength::MA
    precision_policy::PP
    function PALC(step::Real, min_step::Real, max_step::Real, max_steps::Integer,
                  direction::Integer, corrector::C, controller::CTL, linear_solver::LS,
                  newton_tol::NT, step_tol::XT, max_newton::Integer, max_angle::Real,
                  polish_seed::Bool, detect_folds::Bool, detect_branch_points::Bool,
                  parameter_bounds::PB, max_arclength::MA,
                  precision_policy::PP) where {C<:AbstractCorrector, CTL<:AbstractStepController,
                                               LS<:AbstractBorderedSolver, NT, XT, PB, MA,
                                               PP<:PrecisionPolicy}
        _check_positive_weight("step", step)
        _check_positive_weight("min_step", min_step)
        _check_positive_weight("max_step", max_step)
        min_step <= step <= max_step ||
            throw(ArgumentError(lazy"Require min_step ⩽ step ⩽ max_step, got ($min_step, $step, $max_step)."))
        ms = _check_positive_int("max_steps", max_steps; min_val = 0)
        !(direction isa Bool) && direction in (-1, 1) ||
            throw(ArgumentError(lazy"Got direction = $direction. Choose +1 or -1."))
        if linear_solver isa KrylovBordered && detect_branch_points
            throw(ArgumentError("Online determinant-sign branch-point detection requires a matrix-based bordered solver; set detect_branch_points = false when using KrylovBordered."))
        end
        mn = _check_positive_int("max_newton", max_newton)
        _check_positive_weight("max_angle", max_angle)
        max_angle < π || throw(ArgumentError(lazy"Got max_angle = $max_angle. Require 0 < max_angle < π."))
        if !isnothing(newton_tol)
            _check_positive_weight("newton_tol", newton_tol)
        end
        if !isnothing(step_tol)
            _check_positive_weight("step_tol", step_tol)
        end
        if !isnothing(parameter_bounds)
            pmin, pmax = parameter_bounds
            _check_real_scalar("parameter_bounds[1]", pmin)
            _check_real_scalar("parameter_bounds[2]", pmax)
            pmin < pmax || throw(ArgumentError(lazy"Require parameter_bounds[1] < parameter_bounds[2], got $parameter_bounds."))
        end
        !(max_arclength isa Bool) && !isnan(max_arclength) && max_arclength > 0 ||
            throw(ArgumentError(lazy"Got max_arclength = $max_arclength. Give a positive value (or Inf)."))
        ST = promote_type(typeof(step), typeof(min_step), typeof(max_step), typeof(max_angle))
        return new{ST, C, CTL, LS, NT, XT, PB, MA, PP}(
            ST(step), ST(min_step), ST(max_step), ms, Int(direction),
            corrector, controller, linear_solver, newton_tol, step_tol, mn,
            ST(max_angle), polish_seed, detect_folds, detect_branch_points,
            parameter_bounds, max_arclength, precision_policy)
    end
end

function PALC(; step::Real = 0.1, min_step::Real = 1e-6, max_step::Real = 0.5,
              max_steps::Integer = 100, direction::Integer = 1,
              corrector::AbstractCorrector = PseudoArclengthCorrector(),
              controller::AbstractStepController = ContentController(),
              linear_solver::AbstractBorderedSolver = BEMBordered(),
              newton_tol = nothing, step_tol = nothing, max_newton::Integer = 12,
              max_angle::Real = π / 3, polish_seed::Bool = true,
              detect_folds::Bool = true, detect_branch_points::Bool = false,
              parameter_bounds = nothing, max_arclength::Real = Inf,
              precision_policy::PrecisionPolicy = PrecisionPolicy(; mode = :warn))
    return PALC(step, min_step, max_step, max_steps, direction,
                corrector, controller, linear_solver, newton_tol, step_tol,
                max_newton, max_angle, polish_seed, detect_folds,
                detect_branch_points, parameter_bounds, max_arclength, precision_policy)
end

# ---------------------------------------------------------------------------
# Internal PALC linear-algebra and tangent helpers
# ---------------------------------------------------------------------------

mutable struct WorkCounters
    factorizations::Int
    linear_solves::Int
    residual_evals::Int
end
WorkCounters() = WorkCounters(0, 0, 0)

function _eval_res(prob::ZeroProblem, u::Vector{T}, p::T, cnt::WorkCounters) where {T}
    cnt.residual_evals += 1
    return Vector{T}(evaluate_residual(prob, u, p))
end

# Solve bordered system [D(u, p); row_u' row_p] [dx; dp] = [rhs_u; rhs_p]
# supporting both matrix-based solvers and matrix-free KrylovBordered!
function _solve_palc_linear(prob::ZeroProblem, u::Vector{T}, p::T,
                            row_u::Vector{T}, row_p::T,
                            rhs_u::Vector{T}, rhs_p::T,
                            solver::AbstractBorderedSolver,
                            cnt::WorkCounters;
                            cached_jac = nothing) where {T<:AbstractFloat}
    if solver isa KrylovBordered
        op = (v, μ) -> begin
            cnt.residual_evals += 1
            rx = evaluate_jvp(prob, u, p, v, μ)
            ry = T(dot(row_u, v)) + row_p * μ
            return (rx, ry)
        end
        cnt.linear_solves += 1
        sol = bordered_solve(op, rhs_u, rhs_p; solver = solver)
        return (sol = sol, jac = nothing, fac = nothing)
    end
    A, b = if isnothing(cached_jac)
        cnt.factorizations += 1
        evaluate_jacobian(prob, u, p)
    else
        cached_jac
    end
    fac = factorize_bordered(A, b, row_u, row_p; solver = solver)
    cnt.linear_solves += 1
    sol = bordered_solve(fac, rhs_u, rhs_p)
    return (sol = sol, jac = (A, b), fac = fac)
end

# Compute oriented unit tangent (t_u, t_p) at (u, p) aligned with orient = (a_u, a_p).
function _compute_tangent(prob::ZeroProblem, u::Vector{T}, p::T,
                          a_u::Vector{T}, a_p::T,
                          solver::AbstractBorderedSolver,
                          cnt::WorkCounters;
                          cached_jac = nothing) where {T<:AbstractFloat}
    Wa_u, Wa_p = metric_covector(prob.metric, a_u, a_p)
    n = length(u)
    out = _solve_palc_linear(prob, u, p, Wa_u, Wa_p, zeros(T, n), one(T), solver, cnt; cached_jac = cached_jac)
    v_u, v_p = out.sol.x, out.sol.y
    if !out.sol.converged || !all(isfinite, v_u) || !isfinite(v_p)
        return (ok = false, t_u = zero(u), t_p = zero(T), jac = out.jac, det_sign = 0, sol = out.sol)
    end
    nm = T(metric_norm(prob.metric, v_u, v_p))
    (isfinite(nm) && nm > zero(T)) ||
        return (ok = false, t_u = zero(u), t_p = zero(T), jac = out.jac, det_sign = 0, sol = out.sol)
    t_u = Vector{T}(v_u ./ nm)
    t_p = T(v_p / nm)
    if metric_dot(prob.metric, a_u, a_p, t_u, t_p) < zero(T)
        t_u .= -t_u
        t_p = -t_p
    end
    # Verify normalized tangent defect ‖J t‖_∞ and unit metric norm before accepting!
    jt_tol = max(T(1e-4), T(256) * sqrt(eps(T)))
    if !isnothing(out.jac)
        A, b = out.jac
        jt_res = norm(A * t_u .+ b .* t_p, Inf)
        j_scale = max(one(T), maximum(abs, A), norm(b, Inf))
        (isfinite(jt_res) && jt_res <= jt_tol * j_scale) ||
            return (ok = false, t_u = zero(u), t_p = zero(T), jac = out.jac, det_sign = 0, sol = out.sol)
    else
        jt_vec = evaluate_jvp(prob, u, p, t_u, t_p)
        jt_res = norm(jt_vec, Inf)
        (isfinite(jt_res) && jt_res <= jt_tol * max(one(T), T(out.sol.residual_x) + one(T))) ||
            return (ok = false, t_u = zero(u), t_p = zero(T), jac = out.jac, det_sign = 0, sol = out.sol)
    end
    det_s = if !isnothing(out.jac)
        A, b = out.jac
        Wt_u, Wt_p = metric_covector(prob.metric, t_u, t_p)
        M_aug = vcat(hcat(A, b), hcat(transpose(Wt_u), Wt_p))
        _lu_det_sign(M_aug)
    else
        0
    end
    return (ok = true, t_u = t_u, t_p = t_p, jac = out.jac, det_sign = det_s, sol = out.sol)
end

# Compute initial tangent when none is provided: try parameter direction first, else transverse/SVD nullspace.
function _initial_tangent(prob::ZeroProblem, u::Vector{T}, p::T,
                          direction::Int, solver::AbstractBorderedSolver,
                          cnt::WorkCounters) where {T<:AbstractFloat}
    n = length(u)
    dir = T(direction)
    if !(solver isa KrylovBordered)
        A, b = evaluate_jacobian(prob, u, p)
        cnt.factorizations += 1
        D = hcat(A, b)
        svD = _generic_svd(D)
        scale_D = isempty(svD.S) ? zero(T) : max(one(T), svD.S[1])
        rank_D = _numerical_rank(svD.S, n, n + 1; scale = scale_D)
        rank_D == n || return (ok = false, t_u = zero(u), t_p = zero(T), jac = (A, b), det_sign = 0, sol = nothing)
        # Check if A is well-conditioned enough to orient along p; else use right nullspace of D.
        svA = _generic_svd(A)
        smaxA = isempty(svA.S) ? zero(T) : svA.S[1]
        sminA = isempty(svA.S) ? zero(T) : svA.S[end]
        if smaxA > zero(T) && sminA > T(100) * sqrt(eps(T)) * smaxA
            a_u = zeros(T, n)
            a_p = dir
            tan_try = _compute_tangent(prob, u, p, a_u, a_p, solver, cnt; cached_jac = (A, b))
            tan_try.ok && return tan_try
        end
        v = copy(svD.Vt[n + 1, :])
        v_u, v_p = v[1:n], v[n + 1]
        # Deterministic orientation: prefer positive p if significant, else largest magnitude state entry.
        if abs(v_p) > T(1e-6) * norm(v)
            v_p * dir < zero(T) && (v_u .= -v_u; v_p = -v_p)
        else
            imax = argmax(abs.(v_u))
            v_u[imax] * dir < zero(T) && (v_u .= -v_u; v_p = -v_p)
        end
        nm = T(metric_norm(prob.metric, v_u, v_p))
        (isfinite(nm) && nm > zero(T)) ||
            return (ok = false, t_u = zero(u), t_p = zero(T), jac = (A, b), det_sign = 0, sol = nothing)
        t_u, t_p = Vector{T}(v_u ./ nm), T(v_p / nm)
        Wt_u, Wt_p = metric_covector(prob.metric, t_u, t_p)
        M_aug = vcat(D, hcat(transpose(Wt_u), Wt_p))
        return (ok = true, t_u = t_u, t_p = t_p, jac = (A, b), det_sign = _lu_det_sign(M_aug), sol = nothing)
    end
    # Matrix-free Krylov path: try parameter border first, then transverse coordinate borders (e.g. exact folds!).
    tan_p = _compute_tangent(prob, u, p, zeros(T, n), dir, solver, cnt)
    tan_p.ok && return tan_p
    for j in 1:min(n, 16)
        ej = zeros(T, n)
        ej[j] = dir
        tan_j = _compute_tangent(prob, u, p, ej, zero(T), solver, cnt)
        tan_j.ok && return tan_j
    end
    return tan_p
end

# Corrector: PseudoArclengthCorrector or MoorePenroseCorrector.
function _correct_point(prob::ZeroProblem, u_pred::Vector{T}, p_pred::T,
                        t_u::Vector{T}, t_p::T,
                        method::PALC, tol_r::T, tol_x::T,
                        cnt::WorkCounters) where {T<:AbstractFloat}
    u = copy(u_pred)
    p = p_pred
    n = length(u)
    Wt_u, Wt_p = metric_covector(prob.metric, t_u, t_p)
    step_norms = T[]
    last_lin_res = zero(T)
    last_jac = nothing
    converged = false
    iters = 0
    r_norm = T(Inf)
    g_norm = zero(T)
    first_step_norm = zero(T)
    second_step_norm = zero(T)

    for k in 1:method.max_newton
        iters = k
        F = _eval_res(prob, u, p, cnt)
        r_norm = norm(F, Inf)
        g_val = method.corrector isa PseudoArclengthCorrector ?
                T(metric_dot(prob.metric, t_u, t_p, u .- u_pred, p - p_pred)) : zero(T)
        g_norm = abs(g_val)
        if r_norm <= tol_r && g_norm <= tol_r
            converged = true
            break
        end

        if method.corrector isa PseudoArclengthCorrector
            out = _solve_palc_linear(prob, u, p, Wt_u, Wt_p, -F, -g_val, method.linear_solver, cnt)
            out.sol.converged || break
            dx, dp = out.sol.x, out.sol.y
            last_lin_res = T(max(out.sol.residual_x, out.sol.residual_y))
            last_jac = out.jac
        else
            # Moore–Penrose minimum-norm step with ONE factorization per linearization!
            # Solve K v = (0, 1) and K d = (-F, 0), then Δ = d - v * (⟨v, d⟩_W / ⟨v, v⟩_W).
            out_d = _solve_palc_linear(prob, u, p, Wt_u, Wt_p, -F, zero(T), method.linear_solver, cnt)
            out_d.sol.converged || break
            d_u, d_p = out_d.sol.x, out_d.sol.y
            last_jac = out_d.jac
            if !isnothing(out_d.fac)
                cnt.linear_solves += 1
                sol_v = bordered_solve(out_d.fac, zeros(T, n), one(T))
                sol_v.converged || break
                v_u, v_p = sol_v.x, sol_v.y
            else
                out_v = _solve_palc_linear(prob, u, p, Wt_u, Wt_p, zeros(T, n), one(T), method.linear_solver, cnt)
                out_v.sol.converged || break
                v_u, v_p = out_v.sol.x, out_v.sol.y
            end
            vv = metric_dot(prob.metric, v_u, v_p, v_u, v_p)
            (!isfinite(vv) || iszero(vv)) && break
            vd = metric_dot(prob.metric, v_u, v_p, d_u, d_p)
            coeff = T(vd / vv)
            dx = d_u .- coeff .* v_u
            dp = d_p - coeff * v_p
            last_lin_res = T(max(out_d.sol.residual_x, out_d.sol.residual_y))
        end

        if !all(isfinite, dx) || !isfinite(dp)
            break
        end
        sn = T(metric_norm(prob.metric, dx, dp))
        push!(step_norms, sn)
        k == 1 && (first_step_norm = sn)
        k == 2 && (second_step_norm = sn)

        u .+= dx
        p += dp

        # Check convergence after update (recompute residual at accepted point!).
        z_scale = max(one(T), T(metric_norm(prob.metric, u, p)))
        if sn <= tol_x * z_scale
            F_new = _eval_res(prob, u, p, cnt)
            r_norm = norm(F_new, Inf)
            g_val = method.corrector isa PseudoArclengthCorrector ?
                    T(metric_dot(prob.metric, t_u, t_p, u .- u_pred, p - p_pred)) : zero(T)
            g_norm = abs(g_val)
            if r_norm <= tol_r && g_norm <= tol_r
                converged = true
                break
            end
        end
        # Early divergence guard after iteration 2.
        if k >= 3 && sn > T(100) * first_step_norm && r_norm > one(T)
            break
        end
    end

    return (
        converged = converged,
        u = u,
        p = p,
        iters = iters,
        residual_norm = r_norm,
        plane_residual = g_norm,
        linear_residual = last_lin_res,
        step_norms = step_norms,
        first_step = first_step_norm,
        second_step = second_step_norm,
        jac = last_jac,
    )
end

# Locate a monitor event e(u, p) = mon.func(u, p) - level = 0 on the manifold
# inside a bracket [0, h] along the chord/tangent from (u0, p0) to (u1, p1).
function _locate_monitor_event(prob::ZeroProblem, u0::Vector{T}, p0::T,
                               t0_u::Vector{T}, t0_p::T,
                               u1::Vector{T}, p1::T, h::T,
                               mon::MonitorFunction, level::T,
                               e0::T, e1::T,
                               method::PALC, tol_r::T, tol_x::T,
                               cnt::WorkCounters) where {T<:AbstractFloat}
    # First attempt direct augmented Newton on (F(u, p), mon(u, p) - level) = 0
    # (COCO Method 1, Dankowicz & Schilder 2013 p. 398), falling back to safeguarded bisection (Method 2).
    θ = iszero(e1 - e0) ? T(0.5) : clamp(-e0 / (e1 - e0), zero(T), one(T))
    u = u0 .+ θ .* (u1 .- u0)
    p = p0 + θ * (p1 - p0)
    tol_ev = max(tol_r, T(64) * eps(T))

    direct_ok = false
    if !(method.linear_solver isa KrylovBordered)
        for _ in 1:15
            F = _eval_res(prob, u, p, cnt)
            ev = T(mon.func(u, p)) - level
            if max(norm(F, Inf), abs(ev)) <= tol_ev
                direct_ok = true
                break
            end
            A, b = evaluate_jacobian(prob, u, p)
            cnt.factorizations += 1
            du_m, dp_m = evaluate_monitor_derivative(mon, u, p)
            sol = bordered_solve(A, b, du_m, dp_m, -F, -ev; solver = DirectBordered())
            cnt.linear_solves += 1
            (!all(isfinite, sol.x) || !isfinite(sol.y)) && break
            u .+= sol.x
            p += sol.y
            if max(norm(sol.x, Inf), abs(sol.y)) <= tol_x
                F_chk = _eval_res(prob, u, p, cnt)
                ev_chk = T(mon.func(u, p)) - level
                if max(norm(F_chk, Inf), abs(ev_chk)) <= T(10) * tol_ev
                    direct_ok = true
                    break
                end
            end
        end
        # Ensure direct Newton stayed inside the bracket interval [0, h] along t0!
        if direct_ok
            proj = T(metric_dot(prob.metric, t0_u, t0_p, u .- u0, p - p0))
            if proj < -T(0.05) * h || proj > T(1.05) * h
                direct_ok = false
            end
        end
    end

    if !direct_ok
        # COCO Method 2: safeguarded secant / bisection in arclength fraction s ∈ [0, h] with manifold correction.
        a_lo, a_hi = zero(T), h
        f_lo, f_hi = e0, e1
        u_best, p_best = copy(u1), p1
        for iter in 1:35
            a_mid = if iter <= 3 || iszero(f_hi - f_lo)
                (a_lo + a_hi) / T(2)
            else
                sec = a_lo - f_lo * (a_hi - a_lo) / (f_hi - f_lo)
                margin = T(0.1) * (a_hi - a_lo)
                (a_lo + margin <= sec <= a_hi - margin) ? sec : (a_lo + a_hi) / T(2)
            end
            u_pr = u0 .+ a_mid .* t0_u
            p_pr = p0 + a_mid * t0_p
            cor = _correct_point(prob, u_pr, p_pr, t0_u, t0_p, method, tol_r, tol_x, cnt)
            if !cor.converged
                a_mid = (a_lo + a_hi) / T(2)
                cor = _correct_point(prob, u0 .+ a_mid .* t0_u, p0 + a_mid * t0_p,
                                     t0_u, t0_p, method, tol_r, tol_x, cnt)
                cor.converged || break
            end
            fm = T(mon.func(cor.u, cor.p)) - level
            u_best, p_best = cor.u, cor.p
            if abs(fm) <= tol_ev || abs(a_hi - a_lo) <= tol_x * max(one(T), h)
                direct_ok = true
                u, p = u_best, p_best
                break
            end
            if (f_lo <= zero(T) && fm <= zero(T)) || (f_lo >= zero(T) && fm >= zero(T))
                a_lo, f_lo = a_mid, fm
            else
                a_hi, f_hi = a_mid, fm
            end
        end
        if !direct_ok
            u, p = u_best, p_best
        end
    end

    F_fin = _eval_res(prob, u, p, cnt)
    ev_fin = T(mon.func(u, p)) - level
    r_fin = norm(F_fin, Inf)
    tan_out = _compute_tangent(prob, u, p, t0_u, t0_p, method.linear_solver, cnt)
    t_u_ev = tan_out.ok ? tan_out.t_u : copy(t0_u)
    t_p_ev = tan_out.ok ? tan_out.t_p : t0_p
    ds_ev = T(metric_norm(prob.metric, u .- u0, p - p0))
    ev_ok = isfinite(r_fin) && isfinite(ev_fin) &&
            r_fin <= T(100) * tol_ev && abs(ev_fin) <= T(100) * tol_ev
    return (
        converged = ev_ok,
        u = u,
        p = p,
        t_u = t_u_ev,
        t_p = t_p_ev,
        ds = ds_ev,
        residual = r_fin,
        event_error = abs(ev_fin),
    )
end

# ---------------------------------------------------------------------------
# Main PALC entry point: continue_branch
# ---------------------------------------------------------------------------

"""
    continue_branch(prob::ZeroProblem, u0, p0, method::PALC; tangent = nothing)

Trace a one-parameter solution branch `s ↦ (u(s), p(s))` of `prob` starting at
`(u0, p0)` using predictor–corrector pseudo-arclength continuation (`method`),
returning a standardized [`WaveBranch`](@ref).

Validates the staged degree-of-freedom count (`expected_dimension == 1`),
optionally polishes the initial seed onto `F(u, p) = 0`, computes the oriented
unit tangent in `prob.metric`, adapts the step via `method.controller`,
monitors `prob.monitors` for `:boundary`, `:terminal`, and `:special` events
([Dankowicz and Schilder (2013)](@cite:Dankowicz2013), Chapter 15), and
locates simple folds (`:LP`) and branch points (`:BP`)
([Govaerts (2000)](@cite:Govaerts2000), Chapter 4 and §7.8.4).

```jldoctest
julia> using WaveContinuation

julia> prob = ZeroProblem((u, p) -> [u[1]^3 - u[1] + p]);

julia> br = continue_branch(prob, [-1.0], 0.0, PALC(; step = 0.15, max_steps = 30, direction = -1));

julia> length(folds(br)) == 2
true
```
"""
function continue_branch(prob::ZeroProblem, u0::AbstractVector, p0::Real,
                         method::PALC; tangent = nothing)
    T = float(promote_type(eltype(u0), typeof(p0)))
    u = collect(T, u0)
    p = T(p0)
    n = length(u)
    all(isfinite, u) && isfinite(p) ||
        throw(ArgumentError("Initial state u0 and parameter p0 must contain only finite entries."))

    # Check COCO staged dimension bookkeeping.
    dim_info = problem_dimension(prob, u, p)
    dim_info.expected_dimension == 1 ||
        throw(ArgumentError(
            lazy"Expected a 1-dimensional continuation problem (unknowns - equations == 1), got $(dim_info.unknowns) unknowns and $(dim_info.equations) equations (dimension = $(dim_info.expected_dimension))."))

    tol_r = isnothing(method.newton_tol) ? max(T(64) * eps(T), eps(T)^(T(3) / T(4))) : T(method.newton_tol)
    tol_x = isnothing(method.step_tol) ? tol_r : T(method.step_tol)
    cnt = WorkCounters()

    # Optional initial seed polish at fixed p = p0; reject non-finite or unconverged seeds!
    f_init = _eval_res(prob, u, p, cnt)
    seed_iters = 0
    if method.polish_seed && all(isfinite, f_init) && norm(f_init, Inf) > tol_r
        for k in 1:method.max_newton
            seed_iters = k
            f_cur = k == 1 ? f_init : _eval_res(prob, u, p, cnt)
            (!all(isfinite, f_cur) || norm(f_cur, Inf) <= tol_r) && break
            out = _solve_palc_linear(prob, u, p, zeros(T, n), one(T), -f_cur, zero(T),
                                     method.linear_solver, cnt)
            if !out.sol.converged || !all(isfinite, out.sol.x)
                break
            end
            u .+= out.sol.x
            f_after = _eval_res(prob, u, p, cnt)
            (!all(isfinite, f_after)) && break
            norm(out.sol.x, Inf) <= tol_x && norm(f_after, Inf) <= tol_r && break
        end
        f_init = _eval_res(prob, u, p, cnt)
    end
    r_init = all(isfinite, f_init) ? norm(f_init, Inf) : T(NaN)
    seed_ok = isfinite(r_init) && r_init <= max(tol_r, T(10) * sqrt(eps(T)) * max(one(T), norm(u, Inf)))

    if !seed_ok
        mons0 = evaluate_monitors(prob, u, p)
        verdict0 = assess_precision(T, method.precision_policy; condition_number = T(Inf))
        pt0 = BranchPoint(
            copy(u), p, zeros(T, n), zero(T), zero(T), mons0,
            r_init, zero(T), zero(T), seed_iters,
            zero(T), T(Inf), verdict0, :init, 1, false,
        )
        return WaveBranch(
            [pt0], SpecialPoint{T}[], Any[], method, :seed_failed, prob.parameter_name,
            cnt.factorizations, cnt.linear_solves, cnt.residual_evals,
            (dimension = dim_info, arclength = zero(T)),
        )
    end

    # Check initial parameter bounds before launching continuation.
    if !isnothing(method.parameter_bounds)
        pmin_chk, pmax_chk = T(method.parameter_bounds[1]), T(method.parameter_bounds[2])
        if p < pmin_chk || p > pmax_chk
            mons0 = evaluate_monitors(prob, u, p)
            verdict0 = assess_precision(T, method.precision_policy; condition_number = one(T))
            pt0 = BranchPoint(
                copy(u), p, zeros(T, n), zero(T), zero(T), mons0,
                r_init, zero(T), zero(T), seed_iters,
                zero(T), one(T), verdict0, :init, 1, false,
            )
            return WaveBranch(
                [pt0], SpecialPoint{T}[], Any[], method, :out_of_bounds, prob.parameter_name,
                cnt.factorizations, cnt.linear_solves, cnt.residual_evals,
                (dimension = dim_info, arclength = zero(T)),
            )
        end
    end

    # Compute initial oriented unit tangent.
    tan0 = if isnothing(tangent)
        _initial_tangent(prob, u, p, method.direction, method.linear_solver, cnt)
    else
        tu_in, tp_in = tangent
        a_u = collect(T, tu_in)
        a_p = T(tp_in)
        _compute_tangent(prob, u, p, a_u, a_p, method.linear_solver, cnt)
    end
    if !tan0.ok
        mons0 = evaluate_monitors(prob, u, p)
        verdict0 = assess_precision(T, method.precision_policy; condition_number = T(Inf))
        pt0 = BranchPoint(
            copy(u), p, zeros(T, n), zero(T), zero(T), mons0,
            r_init, zero(T), zero(T), seed_iters,
            zero(T), T(Inf), verdict0, :init, 1, false,
        )
        return WaveBranch(
            [pt0], SpecialPoint{T}[], Any[], method, :tangent_failed, prob.parameter_name,
            cnt.factorizations, cnt.linear_solves, cnt.residual_evals,
            (dimension = dim_info, arclength = zero(T)),
        )
    end
    t_u, t_p = tan0.t_u, tan0.t_p
    prev_det_sign = tan0.det_sign

    # Condition estimate at seed.
    cond0 = if !isnothing(tan0.jac)
        A0, b0 = tan0.jac
        Wt0_u, Wt0_p = metric_covector(prob.metric, t_u, t_p)
        M0 = vcat(hcat(A0, b0), hcat(transpose(Wt0_u), Wt0_p))
        sv0 = _generic_svd(M0)
        isempty(sv0.S) || iszero(sv0.S[end]) ? T(Inf) : T(sv0.S[1] / sv0.S[end])
    else
        one(T)
    end
    verdict0 = assess_precision(T, method.precision_policy; condition_number = max(one(T), cond0))
    mons0 = evaluate_monitors(prob, u, p)

    pts = BranchPoint{T, Vector{T}, typeof(mons0), typeof(verdict0)}[]
    specials = SpecialPoint{T}[]

    s_cum = zero(T)
    pt0 = BranchPoint(
        copy(u), p, copy(t_u), t_p, s_cum, mons0,
        r_init, zero(T), zero(T), seed_iters,
        zero(T), cond0, verdict0, :init, 1, true,
    )
    push!(pts, pt0)

    # If the seed starts right on a parameter bound directed strictly outward, stop cleanly at the boundary!
    if !isnothing(method.parameter_bounds)
        pmin_chk, pmax_chk = T(method.parameter_bounds[1]), T(method.parameter_bounds[2])
        b_tol = T(64) * eps(T) * max(one(T), abs(pmin_chk), abs(pmax_chk))
        if (abs(p - pmin_chk) <= b_tol && t_p < -sqrt(eps(T))) ||
           (abs(p - pmax_chk) <= b_tol && t_p > sqrt(eps(T)))
            lv_hit = abs(p - pmin_chk) <= b_tol ? pmin_chk : pmax_chk
            push!(specials, SpecialPoint(
                :boundary, pt0, (1, 1), r_init, true, prob.parameter_name,
                (monitor = prob.parameter_name, level = lv_hit, event_error = abs(p - lv_hit)),
            ))
            return WaveBranch(
                pts, specials, Any[], method, :boundary, prob.parameter_name,
                cnt.factorizations, cnt.linear_solves, cnt.residual_evals,
                (dimension = dim_info, arclength = zero(T)),
            )
        end
    end

    # Assemble parameter_bounds as an implicit boundary monitor if requested.
    all_monitors = copy(prob.monitors)
    if !isnothing(method.parameter_bounds)
        pmin, pmax = method.parameter_bounds
        push!(all_monitors, MonitorFunction(
            prob.parameter_name, (x, q) -> q;
            derivative = (x, q) -> (zeros(eltype(x), length(x)), one(q)),
            active = true, event = :boundary, levels = T[T(pmin), T(pmax)],
        ))
    end

    h = T(method.step)
    h_min = T(method.min_step)
    h_max = T(method.max_step)
    max_ang = T(method.max_angle)
    status = :max_steps

    for step_idx in 1:method.max_steps
        if s_cum >= T(method.max_arclength)
            status = :max_arclength
            break
        end
        # Clip step if close to max_arclength.
        h_rem = T(method.max_arclength) - s_cum
        h_try = min(h, h_rem)

        accepted = false
        cor = nothing
        tan_new = nothing
        h_used = h_try
        ang = zero(T)

        for _retry in 1:40
            # Predictor: COCO midpoint accelerated predictor if CocoAtlasController with θ >= 0.5, else Euler tangent.
            pred_t_u, pred_t_p = t_u, t_p
            h_eff = h_try
            if method.controller isa CocoAtlasController && method.controller.theta >= T(0.5)
                u_mid = u .+ (T(method.controller.theta) * h_try) .* t_u
                p_mid = p + (T(method.controller.theta) * h_try) * t_p
                tan_mid = _compute_tangent(prob, u_mid, p_mid, t_u, t_p, method.linear_solver, cnt)
                if tan_mid.ok
                    proj = T(metric_dot(prob.metric, t_u, t_p, tan_mid.t_u, tan_mid.t_p))
                    if proj > zero(T)
                        pred_t_u, pred_t_p = tan_mid.t_u, tan_mid.t_p
                        h_eff = h_try * proj
                    end
                end
            end

            u_pred = u .+ h_eff .* pred_t_u
            p_pred = p + h_eff * pred_t_p
            cor_try = _correct_point(prob, u_pred, p_pred, pred_t_u, pred_t_p,
                                     method, tol_r, tol_x, cnt)
            if !cor_try.converged
                if h_try <= h_min
                    status = :corrector_failed
                    break
                end
                h_try = max(h_min, h_try * T(0.5))
                continue
            end

            tan_try = _compute_tangent(prob, cor_try.u, cor_try.p, t_u, t_p,
                                       method.linear_solver, cnt)
            if !tan_try.ok
                if h_try <= h_min
                    status = :tangent_failed
                    break
                end
                h_try = max(h_min, h_try * T(0.5))
                continue
            end

            cos_ang = clamp(T(metric_dot(prob.metric, t_u, t_p, tan_try.t_u, tan_try.t_p)), -one(T), one(T))
            ang_try = acos(cos_ang)
            ang_cap = method.controller isa CocoAtlasController ? min(max_ang, T(method.controller.max_angle)) : max_ang

            # Allgower–Georg step rejection rule (f >= 2).
            ag_reject = false
            ag_f = one(T)
            if method.controller isa AllgowerGeorgController
                ctl = method.controller
                δ = cor_try.first_step
                κ = (δ > zero(T) && !iszero(cor_try.second_step)) ? cor_try.second_step / δ : zero(T)
                f_raw = max(sqrt(κ / T(ctl.contraction_target)),
                            sqrt(δ / T(ctl.distance_target)),
                            ang_try / T(ctl.angle_target))
                ag_f = clamp(f_raw, T(0.5), T(2))
                if f_raw >= T(2) && h_try > h_min
                    ag_reject = true
                end
            end

            if (ang_try > ang_cap || cos_ang <= zero(T) || ag_reject) && h_try > h_min
                shrink = method.controller isa ContentController ? T(method.controller.shrink) :
                         method.controller isa CocoAtlasController ? T(method.controller.shrink) : T(0.5)
                h_try = max(h_min, h_try * shrink)
                continue
            end

            accepted = true
            cor = cor_try
            tan_new = tan_try
            h_used = h_try
            ang = ang_try

            # Update next planned step h via selected controller.
            if method.controller isa ContentController
                ctl = method.controller
                if cor.iters <= ctl.fast_iters && ang <= max_ang / T(2)
                    h = min(h_max, h_used * T(ctl.growth))
                else
                    h = h_used
                end
            elseif method.controller isa AutoController
                ctl = method.controller
                if cor.iters <= 3 && ang <= max_ang / T(2)
                    h = min(h_max, h_used * T(ctl.max_growth))
                elseif cor.iters <= 5
                    h = h_used
                else
                    h = max(h_min, h_used * T(ctl.shrink))
                end
            elseif method.controller isa AllgowerGeorgController
                h = clamp(h_used / ag_f, h_min, h_max)
            elseif method.controller isa CocoAtlasController
                ctl = method.controller
                if ang <= T(ctl.max_angle) / T(2)
                    h = min(h_max, h_used * T(ctl.growth))
                else
                    h = h_used
                end
            end
            break
        end

        accepted || break

        # Check ALL candidate events on the traversed segment [0, ds_actual] in exact
        # arclength order: preserve every earlier :special, :LP, and :BP before stopping
        # at the earliest :terminal or :boundary (:terminal wins ties against :boundary!).
        u_new, p_new = cor.u, cor.p
        t_u_new, t_p_new = tan_new.t_u, tan_new.t_p
        ds_actual = T(metric_norm(prob.metric, u_new .- u, p_new - p))
        prev_idx = length(pts)
        new_idx = prev_idx + 1
        tie_tol = T(1e-7) * max(one(T), ds_actual)

        # Helper to test if a monitor crossed a level along the step.
        # Avoids re-triggering at e0 == 0 unless stepping away into a strict violation (handled at init for bounds).
        _crossed(e0, e1) = (e0 < zero(T) && e1 >= zero(T)) || (e0 > zero(T) && e1 <= zero(T))

        # 1. Earliest :boundary crossing on [0, ds_actual].
        hit_boundary = nothing
        for mon in all_monitors
            mon.event === :boundary || continue
            v0 = T(mon.func(u, p))
            v1 = T(mon.func(u_new, p_new))
            for lv_raw in mon.levels
                lv = T(lv_raw)
                e0, e1 = v0 - lv, v1 - lv
                if _crossed(e0, e1)
                    ev_loc = _locate_monitor_event(prob, u, p, t_u, t_p, u_new, p_new,
                                                   ds_actual, mon, lv, e0, e1,
                                                   method, tol_r, tol_x, cnt)
                    if isnothing(hit_boundary) || ev_loc.ds < hit_boundary.ev.ds
                        hit_boundary = (mon = mon, level = lv, ev = ev_loc)
                    end
                end
            end
        end

        # 2. Earliest :terminal crossing on [0, ds_actual] (estimate crossing arclength for ordering!).
        hit_terminal = nothing
        for mon in all_monitors
            mon.event === :terminal || continue
            v0 = T(mon.func(u, p))
            v1 = T(mon.func(u_new, p_new))
            for lv_raw in mon.levels
                lv = T(lv_raw)
                e0, e1 = v0 - lv, v1 - lv
                if _crossed(e0, e1)
                    θ_t = iszero(e1 - e0) ? zero(T) : clamp(abs(e0) / abs(e1 - e0), zero(T), one(T))
                    ds_t = θ_t * ds_actual
                    if isnothing(hit_terminal) || ds_t < hit_terminal.ds_est
                        hit_terminal = (mon = mon, level = lv, v1 = v1, ds_est = ds_t)
                    end
                end
            end
        end

        # Determine earliest stopping event (:terminal wins ties against :boundary!).
        stop_kind = :none
        s_stop = T(Inf)
        if !isnothing(hit_terminal) && !isnothing(hit_boundary)
            if hit_terminal.ds_est <= hit_boundary.ev.ds + tie_tol
                stop_kind = :terminal
                s_stop = hit_terminal.ds_est
            else
                stop_kind = :boundary
                s_stop = hit_boundary.ev.ds
            end
        elseif !isnothing(hit_terminal)
            stop_kind = :terminal
            s_stop = hit_terminal.ds_est
        elseif !isnothing(hit_boundary)
            stop_kind = :boundary
            s_stop = hit_boundary.ev.ds
        end

        # 3. Collect all non-stopping events (:special, :LP, :BP) on [0, ds_actual] with ds <= s_stop!
        bracket_events = Tuple{T, SpecialPoint{T}}[]

        # 3a. :special monitor events.
        for mon in all_monitors
            mon.event === :special || continue
            v0 = T(mon.func(u, p))
            v1 = T(mon.func(u_new, p_new))
            for lv_raw in mon.levels
                lv = T(lv_raw)
                e0, e1 = v0 - lv, v1 - lv
                if _crossed(e0, e1)
                    sp_loc = _locate_monitor_event(prob, u, p, t_u, t_p, u_new, p_new,
                                                   ds_actual, mon, lv, e0, e1,
                                                   method, tol_r, tol_x, cnt)
                    if sp_loc.ds <= s_stop + tie_tol
                        mons_sp = evaluate_monitors(prob, sp_loc.u, sp_loc.p)
                        v_sp = assess_precision(T, method.precision_policy; condition_number = one(T))
                        pt_sp = BranchPoint(
                            sp_loc.u, sp_loc.p, sp_loc.t_u, sp_loc.t_p, s_cum + sp_loc.ds, mons_sp,
                            T(sp_loc.residual), zero(T), T(sp_loc.ds), 0, zero(T), one(T),
                            v_sp, :special, prev_idx, sp_loc.converged,
                        )
                        sp_rec = SpecialPoint(
                            :special, pt_sp, (prev_idx, new_idx), T(sp_loc.residual),
                            sp_loc.converged, mon.name,
                            (monitor = mon.name, level = lv, event_error = T(sp_loc.event_error)),
                        )
                        push!(bracket_events, (T(sp_loc.ds), sp_rec))
                    end
                end
            end
        end

        # 3b. Online simple fold (:LP) detection from sign change of tangent_param t_p.
        # Check across the full step (even if a boundary/terminal stops later on the same step!).
        if method.detect_folds && ((t_p > zero(T) && t_p_new < zero(T)) ||
                                   (t_p < zero(T) && t_p_new > zero(T)))
            θ_lp = clamp(abs(t_p) / (abs(t_p) + abs(t_p_new)), zero(T), one(T))
            u_g = u .+ θ_lp .* (u_new .- u)
            p_g = p + θ_lp * (p_new - p)
            lp = locate_fold(prob, u_g, p_g; bracket = (prev_idx, new_idx),
                             tol = tol_r, linear_solver = method.linear_solver)
            if lp.converged && lp.diagnostics.is_quadratic_fold
                ds_lp = T(metric_norm(prob.metric, lp.point.state .- u, lp.point.parameter - p))
                if ds_lp <= s_stop + tie_tol
                    pt_lp = BranchPoint(
                        lp.point.state, lp.point.parameter, lp.point.tangent_state, lp.point.tangent_param,
                        s_cum + ds_lp, lp.point.monitors, lp.point.residual_norm, zero(T), ds_lp,
                        lp.point.newton_iters, lp.point.linear_residual, lp.point.condition_estimate,
                        lp.point.precision_verdict, :LP, prev_idx, true,
                    )
                    lp_rec = SpecialPoint(:LP, pt_lp, (prev_idx, new_idx), lp.residual, lp.converged, :LP, lp.diagnostics)
                    push!(bracket_events, (ds_lp, lp_rec))
                end
            end
        end

        # 3c. Online simple branch point (:BP) detection from sign flip of det([D; tᵀ]).
        cur_det_sign = tan_new.det_sign
        if method.detect_branch_points && prev_det_sign != 0 && cur_det_sign != 0 &&
           prev_det_sign != cur_det_sign
            u_g = (u .+ u_new) ./ T(2)
            p_g = (p + p_new) / T(2)
            bp = locate_branch_point(prob, u_g, p_g;
                                     incoming_tangent = (t_u, t_p),
                                     bracket = (prev_idx, new_idx), tol = tol_r)
            if bp.converged && bp.diagnostics.is_simple_bp
                ds_bp = T(metric_norm(prob.metric, bp.point.state .- u, bp.point.parameter - p))
                if ds_bp <= s_stop + tie_tol
                    pt_bp = BranchPoint(
                        bp.point.state, bp.point.parameter, bp.point.tangent_state, bp.point.tangent_param,
                        s_cum + ds_bp, bp.point.monitors, bp.point.residual_norm, zero(T), ds_bp,
                        bp.point.newton_iters, bp.point.linear_residual, bp.point.condition_estimate,
                        bp.point.precision_verdict, :BP, prev_idx, true,
                    )
                    bp_rec = SpecialPoint(:BP, pt_bp, (prev_idx, new_idx), bp.residual, bp.converged, :BP, bp.diagnostics)
                    push!(bracket_events, (ds_bp, bp_rec))
                end
            end
        end

        if !isempty(bracket_events)
            sort!(bracket_events; by = first)
            for (_, sp_rec) in bracket_events
                push!(specials, sp_rec)
            end
        end

        # 4. Execute stopping event if triggered, otherwise append regular point and advance.
        if stop_kind === :terminal
            s_term = s_cum + ds_actual
            mons_term = evaluate_monitors(prob, u_new, p_new)
            v_term = assess_precision(T, method.precision_policy; condition_number = one(T))
            pt_term = BranchPoint(
                copy(u_new), p_new, copy(t_u_new), t_p_new, s_term, mons_term,
                cor.residual_norm, cor.plane_residual, ds_actual, cor.iters,
                cor.linear_residual, one(T), v_term, :terminal, new_idx, false,
            )
            push!(pts, pt_term)
            push!(specials, SpecialPoint(
                :terminal, pt_term, (prev_idx, new_idx), cor.residual_norm,
                true, hit_terminal.mon.name,
                (monitor = hit_terminal.mon.name, level = hit_terminal.level,
                 value = hit_terminal.v1, segment_valid = false),
            ))
            status = :terminal
            break
        elseif stop_kind === :boundary
            ev = hit_boundary.ev
            s_ev = s_cum + ev.ds
            mons_ev = evaluate_monitors(prob, ev.u, ev.p)
            v_ev = assess_precision(T, method.precision_policy; condition_number = one(T))
            pt_ev = BranchPoint(
                ev.u, ev.p, ev.t_u, ev.t_p, s_ev, mons_ev,
                T(ev.residual), zero(T), T(ev.ds), 0, zero(T), one(T),
                v_ev, :boundary, new_idx, ev.converged,
            )
            push!(pts, pt_ev)
            push!(specials, SpecialPoint(
                :boundary, pt_ev, (prev_idx, new_idx), T(ev.residual),
                ev.converged, hit_boundary.mon.name,
                (monitor = hit_boundary.mon.name, level = hit_boundary.level,
                 event_error = T(ev.event_error)),
            ))
            status = :boundary
            break
        end

        cond_k = if !isnothing(tan_new.jac)
            Ak, bk = tan_new.jac
            Wtk_u, Wtk_p = metric_covector(prob.metric, t_u_new, t_p_new)
            Mk = vcat(hcat(Ak, bk), hcat(transpose(Wtk_u), Wtk_p))
            svk = _generic_svd(Mk)
            isempty(svk.S) || iszero(svk.S[end]) ? T(Inf) : T(svk.S[1] / svk.S[end])
        else
            one(T)
        end
        verdict_k = assess_precision(T, method.precision_policy; condition_number = max(one(T), cond_k))
        mons_k = evaluate_monitors(prob, u_new, p_new)
        s_next = s_cum + ds_actual
        pt_new = BranchPoint(
            copy(u_new), p_new, copy(t_u_new), t_p_new, s_next, mons_k,
            cor.residual_norm, cor.plane_residual, ds_actual, cor.iters,
            cor.linear_residual, cond_k, verdict_k, :regular, new_idx, true,
        )
        push!(pts, pt_new)

        # Advance state.
        u = u_new
        p = p_new
        t_u = t_u_new
        t_p = t_p_new
        s_cum = s_next
        prev_det_sign = cur_det_sign
    end

    return WaveBranch(
        pts, specials, Any[], method, status, prob.parameter_name,
        cnt.factorizations, cnt.linear_solves, cnt.residual_evals,
        (dimension = dim_info, arclength = s_cum),
    )
end

function Base.show(io::IO, c::PseudoArclengthCorrector)
    print(io, "PseudoArclengthCorrector()")
end
function Base.show(io::IO, c::MoorePenroseCorrector)
    print(io, "MoorePenroseCorrector()")
end
function Base.show(io::IO, c::ContentController)
    print(io, "ContentController(growth=", c.growth, ", shrink=", c.shrink, ", fast_iters=", c.fast_iters, ")")
end
function Base.show(io::IO, c::AutoController)
    print(io, "AutoController(shrink=", c.shrink, ", max_growth=", c.max_growth, ", safety=", c.safety, ")")
end
function Base.show(io::IO, c::AllgowerGeorgController)
    print(io, "AllgowerGeorgController(contraction=", c.contraction_target,
          ", distance=", c.distance_target, ", angle=", c.angle_target, ")")
end
function Base.show(io::IO, c::CocoAtlasController)
    print(io, "CocoAtlasController(theta=", c.theta, ", growth=", c.growth,
          ", shrink=", c.shrink, ")")
end
function Base.show(io::IO, m::PALC)
    print(io, "PALC(step=", m.step, ", max_steps=", m.max_steps,
          ", direction=", m.direction, ", solver=", m.linear_solver, ")")
end
