# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)

# Deflated Newton and Deflated Continuation for discovering multiple and
# disconnected solution branches, following Farrell, Birkisson and Funke (2015),
# Farrell, Beentjes and Birkisson (2016), and Trefethen, Birkisson and Driscoll
# (2017), Chapter 16, pp. 202 and 208.

"""
    DeflationOperator(roots; power = 2, shift = 1, metric = EuclideanMetric())

Define the shifted deflation multiplier of
[Farrell, Birkisson and Funke (2015)](@cite:Farrell2015), Eqs. (2.1)–(2.8),
and [Trefethen, Birkisson and Driscoll (2017)](@cite:Trefethen2017a), p. 202
and Exercise 16.4 on p. 208:

```text
m(u) = ∏_i (‖u − u_i‖_Q^(−power) + shift),       G(u) = m(u) F(u).
```

Evaluating `m(u)` via log-sums prevents overflow when many solutions are
deflated, and the exact logarithmic gradient
`ℓ(u) = D log m(u) = −∑_i power (u − u_i)ᵀ Q / (r_i² (1 + shift r_i^power))`
yields the Sherman–Morrison rank-one Newton step `s_def = s / (1 − ℓ ⋅ s)`
where `J s = −F` ([Farrell, Birkisson and Funke (2015)](@cite:Farrell2015),
Eqs. 3.1–3.4; [Keller (1986)](@cite:Keller1986), p. 35, Lemma 2.29).

```jldoctest
julia> using WaveContinuation

julia> op = DeflationOperator([[1.0]]; power = 2, shift = 1);

julia> isapprox(deflation_factor(op, [2.0]).m, 2.0)
true
```
"""
struct DeflationOperator{V<:AbstractVector, P<:Real, S<:Real, M<:AbstractContinuationMetric}
    roots::Vector{V}
    power::P
    shift::S
    metric::M
    function DeflationOperator(roots::Vector{V}, power::P, shift::S,
                               metric::M) where {V<:AbstractVector, P<:Real, S<:Real, M<:AbstractContinuationMetric}
        _check_real_scalar("power", power)
        power >= 1 || throw(ArgumentError(lazy"Got power = $power. Deflation requires power ⩾ 1 to suppress simple roots."))
        _check_real_scalar("shift", shift)
        shift >= 0 || throw(ArgumentError(lazy"Got shift = $shift. Require shift ⩾ 0."))
        for r in roots
            all(isfinite, r) || throw(ArgumentError("Every deflated root coordinate must be finite."))
        end
        return new{V, P, S, M}(roots, power, shift, metric)
    end
end

function DeflationOperator(roots::AbstractVector{<:AbstractVector};
                           power::Real = 2, shift::Real = 1,
                           metric::AbstractContinuationMetric = EuclideanMetric())
    if isempty(roots)
        V = eltype(roots)
        empty_roots = isconcretetype(V) ? V[] : Vector{Float64}[]
        return DeflationOperator(empty_roots, power, shift, metric)
    end
    rs = [copy(r) for r in roots]
    return DeflationOperator(rs, power, shift, metric)
end
function DeflationOperator(roots::AbstractVector;
                           power::Real = 2, shift::Real = 1,
                           metric::AbstractContinuationMetric = EuclideanMetric())
    if isempty(roots)
        return DeflationOperator(Vector{Float64}[], power, shift, metric)
    end
    all(r -> r isa AbstractVector, roots) ||
        throw(ArgumentError("Each element of roots must be an AbstractVector."))
    rs = AbstractVector[copy(r) for r in roots]
    return DeflationOperator(rs, power, shift, metric)
end
DeflationOperator(; power::Real = 2, shift::Real = 1,
                  metric::AbstractContinuationMetric = EuclideanMetric()) =
    DeflationOperator(Vector{Float64}[], power, shift, metric)

"""
    deflation_factor(op::DeflationOperator, u; pole_tol = nothing)

Return `(; m, log_m, grad_log_m, min_distance, at_pole)` for the deflation
operator `op` evaluated at state `u`. Computes `log_m = ∑ log(r_i^(-p) + σ)`
and `grad_log_m = ∇ log m(u)` stably without forming products of huge powers,
flagging `at_pole = true` when `min_distance ⩽ pole_tol` (defaulting to
`max(64 * eps(T), eps(T)^(3/4))`).

```jldoctest
julia> using WaveContinuation

julia> op = DeflationOperator([[1.0]]; power = 2, shift = 1);

julia> df = deflation_factor(op, [3.0]);

julia> isapprox(df.m, 1.25) && isapprox(df.grad_log_m[1], -0.2)
true
```
"""
function deflation_factor(op::DeflationOperator, u::AbstractVector{T};
                          pole_tol = nothing) where {T<:AbstractFloat}
    all(isfinite, u) || throw(ArgumentError("Evaluation state u must be finite."))
    n = length(u)
    p_def = T(op.power)
    σ = T(op.shift)
    if !isnothing(pole_tol)
        _check_real_scalar("pole_tol", pole_tol)
        pole_tol >= 0 || throw(ArgumentError(lazy"Got pole_tol = $pole_tol. Require pole_tol ⩾ 0."))
    end
    ptol = isnothing(pole_tol) ? T(16) * eps(T) * max(one(T), norm(u)) : T(pole_tol)
    if isempty(op.roots)
        return (m = one(T), log_m = zero(T), grad_log_m = zeros(T, n),
                min_distance = T(Inf), at_pole = false)
    end
    A = _acc_type(T)
    pA = A(p_def)
    σA = A(σ)
    log_m = zero(A)
    grad = zeros(A, n)
    min_r = A(Inf)
    for r_root in op.roots
        length(r_root) == n ||
            throw(DimensionMismatch(lazy"Deflated root length $(length(r_root)) does not match state length $n."))
        # Scale difference to avoid overflow/underflow in r^2 at huge distances (e.g. r = 1e100).
        diff = T[u[i] - T(r_root[i]) for i in 1:n]
        sc = maximum(abs, diff)
        if sc <= A(ptol)
            # Check exact metric norm for small differences.
            r2_small = A(metric_dot(op.metric, diff, diff))
            r = sqrt(max(zero(A), r2_small))
            r < min_r && (min_r = r)
            if r <= A(ptol)
                return (m = T(Inf), log_m = T(Inf), grad_log_m = fill(T(NaN), n),
                        min_distance = T(r), at_pole = true)
            end
            sc = one(T)
        end
        diff_sc = diff ./ sc
        r_sc = sqrt(max(zero(A), A(metric_dot(op.metric, diff_sc, diff_sc))))
        r = A(sc) * r_sc
        r < min_r && (min_r = r)
        if r <= A(ptol)
            return (m = T(Inf), log_m = T(Inf), grad_log_m = fill(T(NaN), n),
                    min_distance = T(r), at_pole = true)
        end
        log_r = log(A(sc)) + log(r_sc)
        Qdiff_sc = metric_state_covector(op.metric, diff_sc)
        # Separate σ == 0 from σ > 0 and use log-space to avoid 0 * Inf = NaN at large r^p.
        if iszero(σA)
            log_m += -pA * log_r
            # ∇ log(r^(-p)) = -p (Q diff) / r^2 = (-p / (sc * r_sc^2)) * (Q diff_sc).
            coeff_sc = -pA / (A(sc) * r_sc * r_sc)
        else
            log_srp = log(σA) + pA * log_r
            if log_srp <= zero(A)
                srp = exp(log_srp)
                log_m += -pA * log_r + log1p(srp)
                coeff_sc = -pA / (A(sc) * r_sc * r_sc * (one(A) + srp))
            else
                inv_srp = exp(-log_srp)
                log_m += log(σA) + log1p(inv_srp)
                coeff_sc = -(pA * inv_srp) / (A(sc) * r_sc * r_sc * (one(A) + inv_srp))
            end
        end
        @inbounds for i in 1:n
            grad[i] += coeff_sc * A(Qdiff_sc[i])
        end
    end
    m_val = T(exp(min(log_m, A(log(floatmax(T) / T(4))))))
    return (m = m_val, log_m = T(log_m), grad_log_m = T.(grad),
            min_distance = T(min_r), at_pole = false)
end

"""
    deflated_residual(prob::ZeroProblem, u, p, op::DeflationOperator)

Evaluate the deflated residual `G(u, p) = m(u) F(u, p)` at fixed parameter `p`
together with the raw residual `F(u, p)` and [`deflation_factor`](@ref) diagnostics.

```jldoctest
julia> using WaveContinuation

julia> prob = ZeroProblem((u, p) -> [u[1]^2 - p]);

julia> op = DeflationOperator([[1.0]]; power = 2, shift = 1);

julia> deflated_residual(prob, [2.0], 1.0, op).deflated[1] ≈ 6.0
true
```
"""
function deflated_residual(prob::ZeroProblem, u::AbstractVector, p::Real, op::DeflationOperator)
    T = float(promote_type(eltype(u), typeof(p)))
    uT = collect(T, u)
    pT = T(p)
    F = Vector{T}(evaluate_residual(prob, uT, pT))
    df = deflation_factor(op, uT)
    G = df.at_pole ? fill(T(Inf), length(F)) : df.m .* F
    return (raw = F, deflated = G, factor = df)
end

"""
    deflated_newton(prob::ZeroProblem, u0, p, known_roots = Vector{Float64}[];
                    power = 2, shift = 1, metric = prob.metric,
                    tol = nothing, step_tol = nothing, maxiter = 40,
                    min_separation = nothing, damping = true,
                    linear_solver = DirectBordered())

Find a new solution `u*` of `F(u, p) = 0` at fixed parameter `p` distinct from
every root in `known_roots` using deflated Newton iteration with the exact
Sherman–Morrison rank-one step update of
[Farrell, Birkisson and Funke (2015)](@cite:Farrell2015), pp. 8–9,
Eqs. (3.1)–(3.4):

```text
J s = −F,        s_def = s / (1 − ℓ ⋅ s),        DG s_def = −G.
```

Guards against approaching a deflated pole, denominator breakdown
`|1 − ℓ ⋅ s| ≪ 1 + |ℓ ⋅ s|`, and singular base Jacobians (falling back to the
explicit rank-one deflated Jacobian `J + F ℓᵀ`). Verifies both the raw
residual `‖F(u*)‖_∞ ⩽ tol` and separation `min_i ‖u* − u_i‖_Q > min_separation`
before reporting `converged = true`. Precision-scaled defaults are
`tol = max(64 * eps(T), eps(T)^(3/4))`, `step_tol = tol`, and
`min_separation = max(1e-4, sqrt(tol))`.

```jldoctest
julia> using WaveContinuation

julia> prob = ZeroProblem((u, p) -> [u[1]^2 - p]);

julia> res = deflated_newton(prob, [0.5], 1.0, [[1.0]]);

julia> res.converged && isapprox(res.state[1], -1.0; atol = 1e-11)
true
```
"""
function deflated_newton(prob::ZeroProblem, u0::AbstractVector, p::Real,
                         known_roots::AbstractVector{<:AbstractVector} = Vector{Float64}[];
                         power::Real = 2, shift::Real = 1,
                         metric::AbstractContinuationMetric = prob.metric,
                         tol = nothing, step_tol = nothing,
                         maxiter::Integer = 40, min_separation = nothing,
                         damping::Bool = true,
                         linear_solver::AbstractBorderedSolver = DirectBordered())
    _check_positive_int("maxiter", maxiter)
    T = float(promote_type(eltype(u0), typeof(p)))
    u = collect(T, u0)
    pT = T(p)
    n = length(u)
    all(isfinite, u) && isfinite(pT) ||
        throw(ArgumentError("Initial guess u0 and parameter p must be finite."))

    if !isnothing(tol)
        _check_positive_weight("tol", tol)
    end
    if !isnothing(step_tol)
        _check_positive_weight("step_tol", step_tol)
    end
    if !isnothing(min_separation)
        _check_real_scalar("min_separation", min_separation)
        min_separation >= 0 || throw(ArgumentError(lazy"Got min_separation = $min_separation. Require min_separation ⩾ 0."))
    end
    tol_r = isnothing(tol) ? max(T(64) * eps(T), eps(T)^(T(3) / T(4))) : T(tol)
    tol_x = isnothing(step_tol) ? tol_r : T(step_tol)
    sep = isnothing(min_separation) ? max(T(1e-4), sqrt(tol_r)) : T(min_separation)

    roots_T = Vector{T}[collect(T, r) for r in known_roots]
    op = DeflationOperator(roots_T; power = power, shift = shift, metric = metric)

    # Reject starting directly on a deflated pole.
    df0 = deflation_factor(op, u)
    if df0.at_pole
        return (converged = false, state = u, raw_residual = T(Inf),
                deflated_residual = T(Inf), iterations = 0,
                min_distance = df0.min_distance, status = :at_pole)
    end

    converged = false
    status = :maxiter
    iters = 0
    raw_norm = T(Inf)
    def_norm = T(Inf)
    min_dist = df0.min_distance

    for k in 1:maxiter
        iters = k
        F = Vector{T}(evaluate_residual(prob, u, pT))
        raw_norm = norm(F, Inf)
        df = deflation_factor(op, u)
        min_dist = df.min_distance
        if df.at_pole
            status = :at_pole
            break
        end
        def_norm = df.m * raw_norm

        if raw_norm <= tol_r && min_dist > sep
            converged = true
            status = :converged
            break
        end
        if raw_norm <= tol_r && min_dist <= sep
            status = :duplicate
            break
        end

        A, _ = evaluate_jacobian(prob, u, pT)
        size(A) == (n, n) ||
            throw(DimensionMismatch(lazy"deflated_newton requires a square state Jacobian A ∈ ℝ^(n×n), got $(size(A))."))

        # Exact Sherman–Morrison rank-one solve: J s = -F, s_def = s / (1 - ℓ⋅s).
        ℓ = df.grad_log_m
        fac = lu(A; check = false)
        step_vec = nothing
        if issuccess(fac)
            s = fac \ (-F)
            if all(isfinite, s)
                ls = T(dot(ℓ, s))
                denom = one(T) - ls
                if isfinite(denom) && abs(denom) > T(64) * eps(T) * (one(T) + abs(ls))
                    step_vec = s ./ denom
                end
            end
        end
        # Fallback when A is singular or denominator nearly cancels: solve (A + F ℓᵀ) Δ = -F directly.
        if isnothing(step_vec)
            M_def = A .+ F * transpose(ℓ)
            fac_d = lu(M_def; check = false)
            if !issuccess(fac_d)
                status = :singular
                break
            end
            step_vec = fac_d \ (-F)
            if !all(isfinite, step_vec)
                status = :breakdown
                break
            end
        end

        # Backtracking line search on the true deflated merit norm (Farrell et al. 2015).
        α = one(T)
        accepted_step = false
        if damping
            for _ in 1:10
                ut = u .+ α .* step_vec
                dft = deflation_factor(op, ut)
                if dft.at_pole
                    α /= T(2)
                    continue
                end
                Ft = Vector{T}(evaluate_residual(prob, ut, pT))
                nt = dft.m * norm(Ft, Inf)
                if isfinite(nt) && (nt < def_norm || norm(Ft, Inf) <= tol_r || α <= T(1) / T(512))
                    u = ut
                    accepted_step = true
                    break
                end
                α /= T(2)
            end
        else
            u = u .+ step_vec
            accepted_step = true
        end
        if !accepted_step
            status = :line_search_failed
            break
        end

        if norm(α .* step_vec, Inf) <= tol_x * max(one(T), norm(u, Inf))
            F_chk = Vector{T}(evaluate_residual(prob, u, pT))
            df_chk = deflation_factor(op, u)
            raw_norm = norm(F_chk, Inf)
            min_dist = df_chk.min_distance
            def_norm = df_chk.at_pole ? T(Inf) : df_chk.m * raw_norm
            if raw_norm <= tol_r && min_dist > sep
                converged = true
                status = :converged
                break
            elseif raw_norm <= tol_r && min_dist <= sep
                status = :duplicate
                break
            end
        end
    end

    # Refresh diagnostics on the final state so the returned residual and status are never stale.
    if !converged && status === :maxiter && all(isfinite, u)
        F_fin = Vector{T}(evaluate_residual(prob, u, pT))
        df_fin = deflation_factor(op, u)
        raw_norm = norm(F_fin, Inf)
        min_dist = df_fin.min_distance
        def_norm = df_fin.at_pole ? T(Inf) : df_fin.m * raw_norm
        if df_fin.at_pole
            status = :at_pole
        elseif isfinite(raw_norm) && raw_norm <= tol_r && min_dist > sep
            converged = true
            status = :converged
        elseif isfinite(raw_norm) && raw_norm <= tol_r && min_dist <= sep
            status = :duplicate
        end
    end

    return (
        converged = converged,
        state = u,
        raw_residual = raw_norm,
        deflated_residual = def_norm,
        iterations = iters,
        min_distance = min_dist,
        status = status,
    )
end

"""
    deflated_continuation(prob::ZeroProblem, seeds, p_grid;
                          power = 2, shift = 1, max_discoveries = 8,
                          tol = nothing, maxiter = 40, min_separation = nothing,
                          symmetry_maps = ())

Execute two-pass Deflated Continuation along parameter grid `p_grid` following
Algorithm 2.1 of [Farrell, Beentjes and Birkisson (2016)](@cite:Farrell2016),
pp. 3–5. In the first pass (continuation), each known seed `u₀ ∈ S(p_k)` runs
deflated Newton once at `p_{k+1}` and deflates every converged root
immediately. In the second pass (discovery), each seed `u₀ ∈ S(p_k)` repeats
deflated Newton at `p_{k+1}` (up to `max_discoveries` new solutions per seed)
until no new distinct solution is found, uncovering disconnected branches,
isolas, and nonsimple bifurcations without eigendecompositions.

Optional `symmetry_maps` is a tuple of discrete symmetry actions `u -> g(u)`;
each verified symmetric image of a discovered root is also recorded and
deflated. Returns a named tuple `(; parameters, solutions, counts, total_discovered)`,
where `total_discovered` counts all additional roots uncovered during the
Pass-2 discovery searches across all parameter slices (beyond the roots
continued directly in Pass 1). Precision-scaled defaults are
`tol = max(64 * eps(T), eps(T)^(3/4))` and
`min_separation = max(1e-4, sqrt(tol))`.

```jldoctest
julia> using WaveContinuation

julia> prob = ZeroProblem((u, p) -> [u[1] * (u[1]^2 - p)]);

julia> res = deflated_continuation(prob, [[0.0]], [0.0, 0.25, 0.5];
                                   symmetry_maps = (u -> -u,));

julia> res.counts[end] == 3
true
```
"""
function deflated_continuation(prob::ZeroProblem,
                               seeds::AbstractVector{<:AbstractVector},
                               p_grid::AbstractVector{<:Real};
                               power::Real = 2, shift::Real = 1,
                               max_discoveries::Integer = 8,
                               tol = nothing, maxiter::Integer = 40,
                               min_separation = nothing,
                               symmetry_maps::Tuple = ())
    isempty(p_grid) && throw(ArgumentError("Supply a nonempty parameter grid p_grid."))
    isempty(seeds) && throw(ArgumentError("Supply at least one initial seed vector."))
    _check_positive_int("max_discoveries", max_discoveries; min_val = 0)

    if !isnothing(tol)
        _check_positive_weight("tol", tol)
    end
    if !isnothing(min_separation)
        _check_real_scalar("min_separation", min_separation)
        min_separation >= 0 || throw(ArgumentError(lazy"Got min_separation = $min_separation. Require min_separation ⩾ 0."))
    end
    T = float(promote_type(eltype(first(seeds)), eltype(p_grid)))
    tol_r = isnothing(tol) ? max(T(64) * eps(T), eps(T)^(T(3) / T(4))) : T(tol)
    sep = isnothing(min_separation) ? max(T(1e-4), sqrt(tol_r)) : T(min_separation)

    p_vec = collect(T, p_grid)
    all(isfinite, p_vec) || throw(ArgumentError("All entries of p_grid must be finite."))
    initial_seeds = Vector{T}[collect(T, s) for s in seeds]
    for s in initial_seeds
        all(isfinite, s) || throw(ArgumentError("All initial seed coordinates must be finite."))
    end
    current_seeds = copy(initial_seeds)
    all_solutions = Vector{Vector{Vector{T}}}(undef, length(p_vec))
    counts = Vector{Int}(undef, length(p_vec))
    total_disc = 0

    function _add_with_symmetries!(found, u_root, p_val)
        added = 0
        candidates = Vector{T}[u_root]
        for g in symmetry_maps
            img = collect(T, g(u_root))
            if all(isfinite, img) && norm(evaluate_residual(prob, img, p_val), Inf) <= T(10) * tol_r
                push!(candidates, img)
            end
        end
        for cand in candidates
            if all(r -> metric_norm(prob.metric, cand .- r) > sep, found)
                push!(found, cand)
                added += 1
            end
        end
        return added
    end

    for (idx, p_target) in enumerate(p_vec)
        S_next = Vector{T}[]
        # Pass 1: continue each seed from the current solution set once at p_target,
        # deflating every found root immediately.
        for seed in current_seeds
            res = deflated_newton(prob, seed, p_target, S_next;
                                  power = power, shift = shift,
                                  metric = prob.metric, tol = tol_r,
                                  maxiter = maxiter, min_separation = sep)
            if res.converged
                _add_with_symmetries!(S_next, res.state, p_target)
            end
        end
        # Pass 2: hunt for disconnected / secondary branches from current seeds
        # together with any initial seeds distinct from current_seeds.
        discovery_seeds = copy(current_seeds)
        for s0 in initial_seeds
            if all(r -> metric_norm(prob.metric, s0 .- r) > sep, discovery_seeds)
                push!(discovery_seeds, s0)
            end
        end
        for seed in discovery_seeds
            # If the seed itself is already deflated, perturb slightly along each coordinate direction
            # (breaking symmetry when hunting for symmetry-broken branches!).
            for attempt in 1:max_discoveries
                u_start = copy(seed)
                if any(r -> metric_norm(prob.metric, u_start .- r) <= sep, S_next)
                    n = length(u_start)
                    j = mod1(attempt, n)
                    sgn = isodd((attempt - 1) ÷ n + 1) ? one(T) : -one(T)
                    pert = max(T(10) * sep, T(0.05) * max(one(T), norm(u_start, Inf)))
                    u_start[j] += sgn * pert
                end
                res = deflated_newton(prob, u_start, p_target, S_next;
                                      power = power, shift = shift,
                                      metric = prob.metric, tol = tol_r,
                                      maxiter = maxiter, min_separation = sep)
                if res.converged
                    total_disc += _add_with_symmetries!(S_next, res.state, p_target)
                else
                    break
                end
            end
        end
        all_solutions[idx] = S_next
        counts[idx] = length(S_next)
        if !isempty(S_next)
            current_seeds = S_next
        end
    end

    return (
        parameters = p_vec,
        solutions = all_solutions,
        counts = counts,
        total_discovered = total_disc,
    )
end

function Base.show(io::IO, op::DeflationOperator)
    print(io, "DeflationOperator(", length(op.roots), " root(s), power=", op.power,
          ", shift=", op.shift, ")")
end
