# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)

# Staged residual evaluation, exact / matrix-free / finite-difference
# Jacobians, adjoint actions, second-order directional contractions, and
# monitor evaluation across generic floating-point types.

"""
    unpack_staged_state(prob::ZeroProblem, u)

Split an augmented continuation state vector `u` of `prob` into a 3-tuple of
views `(base_state, symmetry_speeds, unfolding_alphas)` matching any attached
[`SymmetryFreezer`](@ref) ([Beyn and Thümmler (2004)](@cite:Beyn2004)) and
[`HamiltonianUnfolding`](@ref) ([Muñoz-Almaraz et al. (2003)](@cite:Munoz-Almaraz2003)).

```jldoctest
julia> using WaveContinuation

julia> prob = ZeroProblem((u, p) -> [u[1]^2 - p]);

julia> base_u, speeds, alphas = unpack_staged_state(prob, [1.0]);

julia> (collect(base_u), length(speeds), length(alphas))
([1.0], 0, 0)
```
"""
function unpack_staged_state(prob::ZeroProblem, u::AbstractVector)
    n_sp = n_symmetry_speeds(prob)
    n_uf = n_unfolding_params(prob)
    n_base = length(u) - n_sp - n_uf
    n_base >= 1 ||
        throw(ArgumentError(lazy"State vector length $(length(u)) cannot hold $n_sp speed(s) and $n_uf unfolding parameter(s)."))
    base_u = view(u, 1:n_base)
    speeds = n_sp == 0 ? view(u, 1:0) : view(u, (n_base + 1):(n_base + n_sp))
    alphas = n_uf == 0 ? view(u, 1:0) : view(u, (n_base + n_sp + 1):length(u))
    return (base_u, speeds, alphas)
end

function _symmetry_generators_at(prob::ZeroProblem, v::AbstractVector, p)
    fz = prob.symmetry_freezer
    isnothing(fz) && return ()
    length(v) == length(fz.reference) ||
        throw(DimensionMismatch("The physical state must match the symmetry reference. Include the speed and unfolding variables in the staged state."))
    if !isnothing(fz.generators)
        return ntuple(j -> fz.generators[j](v), length(fz.generators))
    end
    !isnothing(prob.problem_factory) ||
        throw(ArgumentError("SymmetryFreezer requires explicit `generators` unless ZeroProblem was built with `problem_factory`."))
    wp = prob.problem_factory(p)
    cols = Any[]
    for sym in fz.symmetries
        g = WaterWaveBase.symmetry_generator(wp, sym, v)
        if symmetry_dimension(sym) == 1
            push!(cols, collect(g))
        else
            for comp in g
                push!(cols, collect(comp))
            end
        end
    end
    length(cols) == length(fz.speed_names) ||
        throw(DimensionMismatch("The factory must supply one generator per symmetry speed."))
    return Tuple(cols)
end

function _symmetry_reference_generators(prob::ZeroProblem, p)
    fz = prob.symmetry_freezer
    isnothing(fz) && return ()
    return _symmetry_generators_at(prob, fz.reference, p)
end

# Evaluate full staged residual F_staged(u, p) = (Φ_eff(u, p), R_phase(u), Ψ_inactive(u, p) - target).
# Works for both ordinary floats and ContinuationJet numbers for native-AD ANM!
"""
    evaluate_residual(prob::ZeroProblem, u, p)

Evaluate the full staged residual vector of `prob` at state `u` and parameter
`p`, assembling base equations `Φ(v, p)`, continuous symmetry freezing drift
`−∑ c_j T_j(v)` and phase rows `⟨v − v_ref, T_j(v_ref)⟩_Q`, conservative
unfolding terms `+∑ α_j ∇F_j(v, p)`, and inactive monitor constraints
`Ψ_i(u, p) − target_i`.

```jldoctest
julia> using WaveContinuation

julia> prob = ZeroProblem((u, p) -> [u[1]^2 - p]);

julia> evaluate_residual(prob, [2.0], 3.0)
1-element Vector{Float64}:
 1.0
```
"""
function evaluate_residual(prob::ZeroProblem, u::AbstractVector, p)
    base_u, speeds, alphas = unpack_staged_state(prob, u)
    f_raw = if p isa ContinuationJet && !isnothing(prob.taylor)
        # A glued subproblem can have its own Taylor rule for the physical rows.
        _jet_callback(prob.taylor, base_u, p)
    else
        prob.residual(base_u, p)
    end
    res_base = collect(f_raw)
    if !isnothing(prob.symmetry_freezer)
        gens = _symmetry_generators_at(prob, base_u, p)
        T_eff = promote_type(eltype(res_base), eltype(speeds), map(eltype, gens)...)
        res_base = T_eff.(res_base)
        for j in eachindex(gens)
            res_base .-= speeds[j] .* gens[j]
        end
    end
    if !isnothing(prob.unfolding)
        grads = ntuple(j -> prob.unfolding.gradients[j](base_u, p), length(prob.unfolding.gradients))
        T_eff = promote_type(eltype(res_base), eltype(alphas), map(eltype, grads)...)
        res_base = T_eff.(res_base)
        for j in eachindex(grads)
            res_base .+= alphas[j] .* grads[j]
        end
    end

    extra_rows = Any[]
    if !isnothing(prob.symmetry_freezer)
        fz = prob.symmetry_freezer
        ref_gens = _symmetry_reference_generators(prob, p)
        diff_v = base_u .- fz.reference
        for g0 in ref_gens
            push!(extra_rows, _generic_metric_dot(fz.metric, diff_v, g0))
        end
    end
    for mon in prob.monitors
        if !mon.active
            push!(extra_rows, mon.func(u, p) - mon.target)
        end
    end

    if isempty(extra_rows)
        return res_base
    end
    T_all = promote_type(eltype(res_base), map(typeof, extra_rows)...)
    out = Vector{T_all}(undef, length(res_base) + length(extra_rows))
    @inbounds for i in eachindex(res_base)
        out[i] = res_base[i]
    end
    offset = length(res_base)
    @inbounds for j in eachindex(extra_rows)
        out[offset + j] = extra_rows[j]
    end
    return out
end

# Preserve the real pairing on ordinary scalars. Jet and dual arithmetic
# must retain the derivatives carried in the scalar type.
_metric_scalar(::Type{T}) where {T} = T <: Union{AbstractFloat, Integer, Complex{<:Union{AbstractFloat, Integer}}}

function _generic_metric_dot(m::EuclideanMetric, a::AbstractVector, b::AbstractVector)
    length(a) == length(b) ||
        throw(DimensionMismatch(lazy"Vectors have lengths $(length(a)) and $(length(b))."))
    if _metric_scalar(eltype(a)) && _metric_scalar(eltype(b))
        return metric_dot(m, a, b)
    end
    s = zero(promote_type(eltype(a), eltype(b), typeof(m.state_weight)))
    @inbounds for i in eachindex(a, b)
        s += a[i] * b[i]
    end
    return m.state_weight * s
end

function _generic_metric_dot(m::WeightedMetric, a::AbstractVector, b::AbstractVector)
    length(a) == length(b) == length(m.state_weights) ||
        throw(DimensionMismatch(lazy"Lengths ($(length(a)), $(length(b))) must match metric weight length $(length(m.state_weights))."))
    if _metric_scalar(eltype(a)) && _metric_scalar(eltype(b))
        return metric_dot(m, a, b)
    end
    s = zero(promote_type(eltype(a), eltype(b), eltype(m.state_weights)))
    @inbounds for i in eachindex(a, b, m.state_weights)
        s += m.state_weights[i] * a[i] * b[i]
    end
    return s
end

# Precision-scaled finite-difference step for central differences: h = cbrt(eps(T)) * max(1, |x|).
@inline function _fd_step(::Type{T}, scale::Real = one(T); order::Int = 1) where {T<:AbstractFloat}
    u = unit_roundoff(T)
    base = order == 1 ? cbrt(T(3) * u) : sqrt(sqrt(eps(T)))
    return base * max(one(T), T(abs(scale)))
end

function _fd_param_derivative(f, u::AbstractVector{T}, p::T) where {T<:AbstractFloat}
    h = _fd_step(T, p; order = 1)
    fp = f(u, p + h)
    fm = f(u, p - h)
    return (fp .- fm) ./ (T(2) * h)
end

# Normalize before choosing the physical displacement. A residual may be rectangular.
function _fd_directional(f, u::AbstractVector{T}, p::T, v::AbstractVector{T}, μ::T) where {T<:AbstractFloat}
    vn = max(norm(v), abs(μ))
    iszero(vn) && return zeros(T, length(f(u, p)))
    h = _fd_step(T, max(norm(u), abs(p)))
    du = h .* (v ./ vn)
    dp = h * (μ / vn)
    fp = f(u .+ du, p + dp)
    fm = f(u .- du, p - dp)
    return Vector{T}(((fp .- fm) ./ (T(2) * h)) .* vn)
end

# Only a problem factory can change a generator with p. Differentiate at
# both the current profile and the fixed template, keeping the profile fixed.
function _symmetry_parameter_column(prob, v, speeds, p::T) where {T<:AbstractFloat}
    fz = prob.symmetry_freezer
    h = _fd_step(T, p)
    gp = _symmetry_generators_at(prob, v, p + h)
    gm = _symmetry_generators_at(prob, v, p - h)
    rp = _symmetry_reference_generators(prob, p + h)
    rm = _symmetry_reference_generators(prob, p - h)
    drift = zeros(T, length(v))
    phase = Vector{T}(undef, length(speeds))
    delta = v .- fz.reference
    for j in eachindex(speeds)
        drift .-= speeds[j] .* ((gp[j] .- gm[j]) ./ (T(2) * h))
        phase[j] = metric_dot(fz.metric, delta, (rp[j] .- rm[j]) ./ (T(2) * h))
    end
    return drift, phase
end

function _fd_jacobian(f, u::AbstractVector{T}, p::T) where {T<:AbstractFloat}
    f0 = f(u, p)
    m = length(f0)
    n = length(u)
    A = Matrix{T}(undef, m, n)
    utmp = copy(u)
    for j in 1:n
        uj = u[j]
        h = _fd_step(T, uj; order = 1)
        utmp[j] = uj + h
        fp = f(utmp, p)
        utmp[j] = uj - h
        fm = f(utmp, p)
        utmp[j] = uj
        inv2h = inv(T(2) * h)
        @inbounds for i in 1:m
            A[i, j] = (fp[i] - fm[i]) * inv2h
        end
    end
    b = _fd_param_derivative(f, u, p)
    return (A, b)
end

"""
    evaluate_jacobian(prob::ZeroProblem, u, p)

Compute the full staged Jacobian `(A, b) = (∂F/∂u, ∂F/∂p)` of `prob` at
`(u, p)`. Uses analytic `prob.jacobian` when supplied, columns from `prob.jvp`
when available without an explicit matrix, or precision-scaled centred finite
differences otherwise. Assemble the corresponding rows and columns for
active [`SymmetryFreezer`](@ref), [`HamiltonianUnfolding`](@ref), and inactive
[`MonitorFunction`](@ref) stages.

```jldoctest
julia> using WaveContinuation

julia> prob = ZeroProblem((u, p) -> [u[1]^2 - p]);

julia> A, b = evaluate_jacobian(prob, [2.0], 4.0);

julia> isapprox(A[1, 1], 4.0; atol = 1e-7) && isapprox(b[1], -1.0; atol = 1e-7)
true
```
"""
function evaluate_jacobian(prob::ZeroProblem, u::AbstractVector, p::Real)
    T = float(promote_type(eltype(u), typeof(p)))
    uT = collect(T, u)
    pT = T(p)
    has_staging = !isnothing(prob.symmetry_freezer) || !isnothing(prob.unfolding) || n_inactive_monitors(prob) > 0

    if !has_staging
        if !isnothing(prob.jacobian)
            A_raw, b_raw = prob.jacobian(uT, pT)
            return (Matrix{T}(A_raw), Vector{T}(b_raw))
        elseif !isnothing(prob.jvp)
            n = length(uT)
            b = Vector{T}(prob.jvp(uT, pT, zeros(T, n), one(T)))
            m = length(b)
            A = Matrix{T}(undef, m, n)
            e = zeros(T, n)
            for j in 1:n
                e[j] = one(T)
                A[:, j] .= prob.jvp(uT, pT, e, zero(T))
                e[j] = zero(T)
            end
            return (A, b)
        else
            return _fd_jacobian((x, q) -> evaluate_residual(prob, x, q), uT, pT)
        end
    end

    # Staged assembly: combine exact base Jacobian with symmetry/unfolding/monitor blocks.
    base_u, speeds, alphas = unpack_staged_state(prob, uT)
    n_base = length(base_u)
    n_sp = length(speeds)
    n_uf = length(alphas)
    n_tot = length(uT)

    A_base, b_base = if !isnothing(prob.jacobian)
        Ar, br = prob.jacobian(base_u, pT)
        (Matrix{T}(Ar), Vector{T}(br))
    elseif !isnothing(prob.jvp)
        bb = Vector{T}(prob.jvp(base_u, pT, zeros(T, n_base), one(T)))
        Ab = Matrix{T}(undef, length(bb), n_base)
        e = zeros(T, n_base)
        for j in 1:n_base
            e[j] = one(T)
            Ab[:, j] .= prob.jvp(base_u, pT, e, zero(T))
            e[j] = zero(T)
        end
        (Ab, bb)
    else
        _fd_jacobian((x, q) -> collect(prob.residual(x, q)), collect(base_u), pT)
    end
    m_base = size(A_base, 1)
    m_phase = n_sp
    m_constr = n_inactive_monitors(prob)
    m_tot = m_base + m_phase + m_constr

    A = zeros(T, m_tot, n_tot)
    b = zeros(T, m_tot)
    A[1:m_base, 1:n_base] .= A_base
    b[1:m_base] .= b_base

    if !isnothing(prob.symmetry_freezer)
        fz = prob.symmetry_freezer
        gens = _symmetry_generators_at(prob, base_u, pT)
        ref_gens = _symmetry_reference_generators(prob, pT)
        # Subtract ∑ c_j D_v T_j(v) from A[1:m_base, 1:n_base] and place -T_j(v) in speed columns.
        for j in 1:n_sp
            A[1:m_base, n_base + j] .-= T.(gens[j])
            if !iszero(speeds[j])
                if !isnothing(fz.derivative_generators)
                    dTj = fz.derivative_generators[j](base_u)
                    A[1:m_base, 1:n_base] .-= speeds[j] .* T.(dTj)
                else
                    g_fn = x -> _symmetry_generators_at(prob, x, pT)[j]
                    dTj, _ = _fd_jacobian((x, _) -> collect(g_fn(x)), collect(base_u), pT)
                    A[1:m_base, 1:n_base] .-= speeds[j] .* dTj
                end
            end
            # Fixed-template phase row: (Q T_j(v_ref))ᵀ dv = 0.
            row_vec = metric_state_covector(fz.metric, collect(T, ref_gens[j]))
            A[m_base + j, 1:n_base] .= row_vec
        end
        if isnothing(fz.generators)
            drift, phase = _symmetry_parameter_column(prob, base_u, speeds, pT)
            b[1:m_base] .+= drift
            b[m_base+1:m_base+n_sp] .= phase
        end
    end

    if !isnothing(prob.unfolding)
        uf = prob.unfolding
        for j in 1:n_uf
            gj = collect(T, uf.gradients[j](base_u, pT))
            A[1:m_base, n_base + n_sp + j] .+= gj
            if !iszero(alphas[j])
                if !isnothing(uf.hessian_actions)
                    e = zeros(T, n_base)
                    for col in 1:n_base
                        e[col] = one(T)
                        A[1:m_base, col] .+= alphas[j] .* T.(uf.hessian_actions[j](base_u, pT, e))
                        e[col] = zero(T)
                    end
                    h_p = _fd_param_derivative((x, q) -> collect(T, uf.gradients[j](x, q)), collect(base_u), pT)
                    b[1:m_base] .+= alphas[j] .* h_p
                else
                    dGj, dGp = _fd_jacobian((x, q) -> collect(T, uf.gradients[j](x, q)), collect(base_u), pT)
                    A[1:m_base, 1:n_base] .+= alphas[j] .* dGj
                    b[1:m_base] .+= alphas[j] .* dGp
                end
            end
        end
    end

    row = m_base + m_phase
    for mon in prob.monitors
        if !mon.active
            row += 1
            du_m, dp_m = evaluate_monitor_derivative(mon, uT, pT)
            A[row, :] .= du_m
            b[row] = dp_m
        end
    end
    return (A, b)
end

"""
    evaluate_jvp(prob::ZeroProblem, u, p, v, μ)

Compute the matrix-free directional derivative `D F(u, p) [v; μ] = F_u v + F_p μ`
without assembling the Jacobian matrix when `prob.jvp` is supplied (or via
`WaterWaveBase.jacobian_action`). Otherwise use `prob.jacobian`, a supplied
first-order Taylor rule or centred differences, in that order. The difference
step uses the direction divided by `max(norm(v), abs(μ))`. The result is
rescaled by the same factor.

```jldoctest
julia> using WaveContinuation

julia> prob = ZeroProblem((u, p) -> [u[1]^2 - p]; jvp = (u, p, v, μ) -> [2u[1] * v[1] - μ]);

julia> evaluate_jvp(prob, [3.0], 9.0, [1.0], 2.0)
1-element Vector{Float64}:
 4.0

julia> sine = ZeroProblem((u, p) -> [sin(u[1]) - p]);

julia> only(evaluate_jvp(sine, [0.0], 0.0, [1e9], 0.0)) ≈ 1e9
true
```
"""
function evaluate_jvp(prob::ZeroProblem, u::AbstractVector, p::Real,
                      v::AbstractVector, μ::Real)
    T = float(promote_type(eltype(u), typeof(p), eltype(v), typeof(μ)))
    length(u) == length(v) ||
        throw(DimensionMismatch("The direction must have the same length as the state."))
    uT, vT = collect(T, u), collect(T, v)
    pT, μT = T(p), T(μ)
    if iszero(μT) && iszero(vT)
        return zeros(T, length(evaluate_residual(prob, uT, pT)))
    end
    has_staging = !isnothing(prob.symmetry_freezer) || !isnothing(prob.unfolding) || n_inactive_monitors(prob) > 0

    if !has_staging
        if !isnothing(prob.jvp)
            return Vector{T}(prob.jvp(uT, pT, vT, μT))
        elseif !isnothing(prob.jacobian)
            A, b = prob.jacobian(uT, pT)
            return Vector{T}(A * vT .+ μT .* b)
        end
    end
    # Differentiate all stages together when no base linearization was given.
    if isnothing(prob.jvp) && isnothing(prob.jacobian)
        if !isnothing(prob.taylor)
            # ANM's evaluate_taylor_jet zeros its last input coefficient.
            # Retain the first-order seeds here to obtain the linear term.
            uj = [ContinuationJet(T[x, dx]) for (x, dx) in zip(uT, vT)]
            pj = ContinuationJet(T[pT, μT])
            return T[jet_coeff(y, 1) for y in evaluate_residual(prob, uj, pj)]
        end
        return _fd_directional((x, q) -> evaluate_residual(prob, x, q), uT, pT, vT, μT)
    end

    # Staged matrix-free action when base problem has jvp or jacobian.
    base_u, speeds, alphas = unpack_staged_state(prob, uT)
    base_v, dspeeds, dalphas = unpack_staged_state(prob, vT)
    top = if !isnothing(prob.jvp)
        Vector{T}(prob.jvp(base_u, pT, base_v, μT))
    else
        A_b, b_b = prob.jacobian(base_u, pT)
        Vector{T}(A_b * base_v .+ μT .* b_b)
    end
    if !isnothing(prob.symmetry_freezer)
        fz = prob.symmetry_freezer
        gens = _symmetry_generators_at(prob, base_u, pT)
        for j in eachindex(gens)
            top .-= dspeeds[j] .* T.(gens[j])
            if !iszero(speeds[j])
                if !isnothing(fz.derivative_generators)
                    top .-= speeds[j] .* T.(fz.derivative_generators[j](base_u) * base_v)
                else
                    generator = (x, _) -> _symmetry_generators_at(prob, x, pT)[j]
                    top .-= speeds[j] .* _fd_directional(generator, base_u, pT, base_v, zero(T))
                end
            end
        end
    end
    if !isnothing(prob.unfolding)
        uf = prob.unfolding
        for j in eachindex(uf.gradients)
            top .+= dalphas[j] .* T.(uf.gradients[j](base_u, pT))
            if !iszero(alphas[j])
                if !isnothing(uf.hessian_actions)
                    top .+= alphas[j] .* T.(uf.hessian_actions[j](base_u, pT, base_v))
                    if !iszero(μT)
                        hp = _fd_param_derivative((x, q) -> collect(T, uf.gradients[j](x, q)), collect(base_u), pT)
                        top .+= (alphas[j] * μT) .* hp
                    end
                else
                    top .+= alphas[j] .* _fd_directional(uf.gradients[j], base_u, pT, base_v, μT)
                end
            end
        end
    end
    extra = T[]
    if !isnothing(prob.symmetry_freezer)
        fz = prob.symmetry_freezer
        ref_gens = _symmetry_reference_generators(prob, pT)
        for g0 in ref_gens
            push!(extra, T(metric_dot(fz.metric, base_v, collect(T, g0))))
        end
        if isnothing(fz.generators) && !iszero(μT)
            drift, phase = _symmetry_parameter_column(prob, base_u, speeds, pT)
            top .+= μT .* drift
            extra .+= μT .* phase
        end
    end
    for mon in prob.monitors
        if !mon.active
            du_m, dp_m = evaluate_monitor_derivative(mon, uT, pT)
            push!(extra, dot(du_m, vT) + dp_m * μT)
        end
    end
    return isempty(extra) ? top : vcat(top, extra)
end

"""
    evaluate_adjoint(prob::ZeroProblem, u, p, w)

Compute the adjoint Jacobian action `(Aᵀ w, bᵀ w)` at `(u, p)` on cotangent
vector `w`, using `prob.adjoint_jvp` when supplied and no staging overrides
it, or the transpose of [`evaluate_jacobian`](@ref) otherwise.

```jldoctest
julia> using WaveContinuation

julia> prob = ZeroProblem((u, p) -> [u[1]^2 - p]);

julia> au, ap = evaluate_adjoint(prob, [2.0], 4.0, [3.0]);

julia> isapprox(au[1], 12.0; atol = 1e-6) && isapprox(ap, -3.0; atol = 1e-6)
true
```
"""
function evaluate_adjoint(prob::ZeroProblem, u::AbstractVector, p::Real, w::AbstractVector)
    T = float(promote_type(eltype(u), typeof(p), eltype(w)))
    uT, wT = collect(T, u), collect(T, w)
    pT = T(p)
    has_staging = !isnothing(prob.symmetry_freezer) || !isnothing(prob.unfolding) || n_inactive_monitors(prob) > 0
    if !has_staging && !isnothing(prob.adjoint_jvp)
        au, ap = prob.adjoint_jvp(uT, pT, wT)
        return (Vector{T}(au), T(ap))
    end
    A, b = evaluate_jacobian(prob, uT, pT)
    return (Vector{T}(transpose(A) * wT), T(dot(b, wT)))
end

# The degree-two jet coefficient in direction v is D²F[v,v]/2.
function _polarized_jet(prob, u, p::T, v, μ, w, ν) where {T<:AbstractFloat}
    coefficient(d, a) = evaluate_taylor_jet(prob, [u, d], T[p, a], 2)
    v == w && μ == ν && return T(2) .* coefficient(v, μ)
    return (coefficient(v .+ w, μ + ν) .- coefficient(v .- w, μ - ν)) ./ T(2)
end

# Retry only missing methods on jet arguments. Failures in an explicit
# Taylor rule and unrelated errors in the residual must reach the caller.
_jet_argument(x) = x isa ContinuationJet || x isa AbstractArray{<:ContinuationJet} ||
                   x isa Type{<:ContinuationJet}

function _fd_second(prob, u, p::T, v, μ, w, ν) where {T<:AbstractFloat}
    h = _fd_step(T, max(norm(u), abs(p)); order = 2)
    dv, dp = h .* v, h * μ
    if v == w && μ == ν
        fp = evaluate_residual(prob, u .+ dv, p + dp)
        f0 = evaluate_residual(prob, u, p)
        fm = evaluate_residual(prob, u .- dv, p - dp)
        return Vector{T}(((fp .- f0) .+ (fm .- f0)) ./ (h * h))
    end
    dw, dq = h .* w, h * ν
    fpp = evaluate_residual(prob, u .+ dv .+ dw, p + dp + dq)
    fpm = evaluate_residual(prob, u .+ dv .- dw, p + dp - dq)
    fmp = evaluate_residual(prob, u .- dv .+ dw, p - dp + dq)
    fmm = evaluate_residual(prob, u .- dv .- dw, p - dp - dq)
    return Vector{T}(((fpp .- fpm) .- (fmp .- fmm)) ./ (T(4) * h * h))
end

"""
    evaluate_second_derivative(prob::ZeroProblem, u, p, v1, μ1, v2, μ2)

Compute the bilinear second directional derivative
`D² F(u, p) [(v₁, μ₁), (v₂, μ₂)]` by normalizing the two directions
independently and polarizing the second Taylor coefficient. A supplied
`prob.taylor` takes precedence over native jet arithmetic. For a residual
without jet methods, use precision-scaled centred second differences
(`h ~ eps(T)^(1/4)`) following [Allgower and Georg (2003)](@cite:Allgower2003),
pp. 89–90, Eqs. (8.3.7)–(8.3.11), and [Keller (1986)](@cite:Keller1986), p. 94.

```jldoctest
julia> using WaveContinuation

julia> prob = ZeroProblem((u, p) -> [u[1]^2 - p * u[1]]);

julia> d2 = evaluate_second_derivative(prob, [0.0], 0.0, [1.0], 0.0, [0.0], 1.0);

julia> isapprox(d2[1], -1.0; atol = 1e-5)
true

julia> only(evaluate_second_derivative(prob, [0.0], 0.0, [1.0], 0.0, [1e-18], 0.0)) ≈ 2e-18
true
```
"""
function evaluate_second_derivative(prob::ZeroProblem, u::AbstractVector, p::Real,
                                    v1::AbstractVector, μ1::Real,
                                    v2::AbstractVector, μ2::Real)
    T = float(promote_type(eltype(u), typeof(p), eltype(v1), typeof(μ1), eltype(v2), typeof(μ2)))
    length(v1) == length(u) == length(v2) ||
        throw(DimensionMismatch("Both directions must have the same length as the state."))
    uT, pT = collect(T, u), T(p)
    v, μ = collect(T, v1), T(μ1)
    w, ν = collect(T, v2), T(μ2)
    vn, wn = max(norm(v), abs(μ)), max(norm(w), abs(ν))
    if iszero(vn) || iszero(wn)
        return zeros(T, length(evaluate_residual(prob, uT, pT)))
    end
    v ./= vn
    w ./= wn
    μ /= vn
    ν /= wn
    result = if !isnothing(prob.taylor)
        _polarized_jet(prob, uT, pT, v, μ, w, ν)
    else
        try
            _polarized_jet(prob, uT, pT, v, μ, w, ν)
        catch err
            err isa MethodError && any(_jet_argument, err.args) || rethrow()
            _fd_second(prob, uT, pT, v, μ, w, ν)
        end
    end
    return result .* (vn * wn)
end

"""
    evaluate_monitors(prob::ZeroProblem, u, p)

Evaluate every registered [`MonitorFunction`](@ref), symmetry wave speed, and
unfolding parameter attached to `prob` at `(u, p)`, returning a `NamedTuple`
keyed by monitor name following [Dankowicz and Schilder (2013)](@cite:Dankowicz2013),
Chapter 15.

```jldoctest
julia> using WaveContinuation

julia> prob = add_monitor(ZeroProblem((u, p) -> [u[1]^2 - p]),
                          MonitorFunction(:amp, (u, p) -> abs(u[1])));

julia> evaluate_monitors(prob, [2.0], 4.0)
(amp = 2.0,)
```
"""
function evaluate_monitors(prob::ZeroProblem, u::AbstractVector, p::Real)
    T = float(promote_type(eltype(u), typeof(p)))
    names = Symbol[]
    vals = T[]
    if !isnothing(prob.symmetry_freezer)
        _, speeds, _ = unpack_staged_state(prob, u)
        for (nm, sp) in zip(prob.symmetry_freezer.speed_names, speeds)
            push!(names, nm)
            push!(vals, T(sp))
        end
    end
    if !isnothing(prob.unfolding)
        _, _, alphas = unpack_staged_state(prob, u)
        for (nm, al) in zip(prob.unfolding.names, alphas)
            push!(names, nm)
            push!(vals, T(al))
        end
    end
    for mon in prob.monitors
        push!(names, mon.name)
        push!(vals, T(mon.func(u, p)))
    end
    return NamedTuple{Tuple(names)}(Tuple(vals))
end

"""
    evaluate_monitor_derivative(mon::MonitorFunction, u, p)

Return the partial derivatives `(∂_u mon, ∂_p mon)` of monitor `mon` at `(u, p)`
using its analytical `derivative` callback when provided or centred finite
differences otherwise, following [Dankowicz and Schilder (2013)](@cite:Dankowicz2013),
Chapter 15.

```jldoctest
julia> using WaveContinuation

julia> mon = MonitorFunction(:sq, (u, p) -> u[1]^2 + 2p);

julia> du, dp = evaluate_monitor_derivative(mon, [3.0], 1.0);

julia> isapprox(du[1], 6.0; atol = 1e-6) && isapprox(dp, 2.0; atol = 1e-6)
true
```
"""
function evaluate_monitor_derivative(mon::MonitorFunction, u::AbstractVector{T}, p::T) where {T<:AbstractFloat}
    if !isnothing(mon.derivative)
        du, dp = mon.derivative(u, p)
        return (collect(T, du), T(dp))
    end
    n = length(u)
    du = Vector{T}(undef, n)
    utmp = copy(u)
    for j in 1:n
        uj = u[j]
        h = _fd_step(T, uj; order = 1)
        utmp[j] = uj + h
        fp = T(mon.func(utmp, p))
        utmp[j] = uj - h
        fm = T(mon.func(utmp, p))
        utmp[j] = uj
        du[j] = (fp - fm) / (T(2) * h)
    end
    hp = _fd_step(T, p; order = 1)
    dp = (T(mon.func(u, p + hp)) - T(mon.func(u, p - hp))) / (T(2) * hp)
    return (du, dp)
end
