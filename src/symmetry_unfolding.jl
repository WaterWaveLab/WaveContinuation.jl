# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)

# Continuous symmetry slice diagnostics (Beyn & Thümmler 2004; Beyn et al. 2014),
# conservative unfolding diagnostics (Muñoz-Almaraz et al. 2003; Krauskopf et al. 2007),
# and physical turning-point invariants dE/dc and dI/dc (Longuet-Higgins & Fenton 1974;
# Saffman 1985; Tanaka 1986).

"""
    symmetry_slice_matrix(prob::ZeroProblem, u, p)

Compute the `m × m` cross-gramian matrix `G_{ij} = ⟨T_i(v_ref), T_j(v)⟩_Q`
measuring transversality of the [`SymmetryFreezer`](@ref) phase slice at
state `u` and parameter `p`, following [Beyn et al. (2014)](@cite:Beyn2014a),
pp. 106–107, Eqs. (55)–(60). The phase condition fixes the continuous group
orbit locally whenever `G` is well-conditioned and nonsingular.

```jldoctest
julia> using WaveContinuation, WaterWaveBase

julia> fz = SymmetryFreezer((PhaseRotation(),), [1.0, 0.0]; generators = (v -> [-v[2], v[1]],));

julia> prob = ZeroProblem((u, p) -> [u[1] - p, u[2]]; symmetry_freezer = fz);

julia> symmetry_slice_matrix(prob, [1.0, 0.0, 0.0], 1.0)
1×1 Matrix{Float64}:
 1.0
```
"""
function symmetry_slice_matrix(prob::ZeroProblem, u::AbstractVector, p::Real)
    fz = prob.symmetry_freezer
    isnothing(fz) &&
        throw(ArgumentError("ZeroProblem has no SymmetryFreezer attached."))
    T = float(promote_type(eltype(u), typeof(p)))
    base_u, _, _ = unpack_staged_state(prob, collect(T, u))
    pT = T(p)
    gens = _symmetry_generators_at(prob, base_u, pT)
    ref_gens = _symmetry_reference_generators(prob, pT)
    m = length(gens)
    G = Matrix{T}(undef, m, m)
    for i in 1:m, j in 1:m
        G[i, j] = T(metric_dot(fz.metric, collect(T, ref_gens[i]), collect(T, gens[j])))
    end
    return G
end

"""
    update_symmetry_reference(prob::ZeroProblem, u_new; p = nothing)

Return a new [`ZeroProblem`](@ref) whose [`SymmetryFreezer`](@ref) template
reference `v_ref` is updated to the base state extracted from `u_new`, keeping
the phase slice orthogonal along long branches where the profile rotates far
from the initial template ([Beyn et al. (2014)](@cite:Beyn2014a), pp. 106–107).
The new template must have independent generators in the slice metric.
Explicit generators are checked even when `p` is omitted. Supply `p` when
the generators come from the parameter-dependent problem factory.

```jldoctest
julia> using WaveContinuation, WaterWaveBase

julia> fz = SymmetryFreezer((PhaseRotation(),), [1.0, 0.0]; generators = (v -> [-v[2], v[1]],));

julia> prob = ZeroProblem((u, p) -> [u[1] - p, u[2]]; symmetry_freezer = fz);

julia> prob2 = update_symmetry_reference(prob, [0.0, 1.0, 0.0]; p = 1.0);

julia> prob2.symmetry_freezer.reference
2-element Vector{Float64}:
 0.0
 1.0
```
"""
function update_symmetry_reference(prob::ZeroProblem, u_new::AbstractVector; p = nothing)
    fz = prob.symmetry_freezer
    isnothing(fz) &&
        throw(ArgumentError("ZeroProblem has no SymmetryFreezer attached."))
    isnothing(fz.generators) && isnothing(p) &&
        throw(ArgumentError("Supply p to evaluate the symmetry generators from the problem factory."))
    base_u = collect(unpack_staged_state(prob, u_new)[1])
    length(base_u) == length(fz.reference) ||
        throw(DimensionMismatch("Supply the complete staged state for the existing symmetry reference."))
    fz_new = SymmetryFreezer(fz.symmetries, base_u, fz.generators, fz.derivative_generators,
                             fz.metric, copy(fz.speed_names))
    prob_new = freeze_symmetry(prob, fz_new)
    # Explicit generators take only the state. No factory is called in that case.
    parameter = isnothing(p) ? zero(float(eltype(u_new))) : p
    G = symmetry_slice_matrix(prob_new, u_new, parameter)
    scale = maximum(abs, G)
    isfinite(scale) && !iszero(scale) ||
        throw(ArgumentError("The symmetry slice has a nonfinite or vanishing generator."))
    s = _generic_svd(G ./ scale).S
    _numerical_rank(s, size(G)...) == size(G, 1) ||
        throw(ArgumentError("The new symmetry reference has linearly dependent generators."))
    return prob_new
end

"""
    branch_derivative(branch::WaveBranch, name::Symbol; wrt = :arclength)

Compute the derivative `dΨ/ds` (with `wrt = :arclength`) or `dΨ/dp` (with
`wrt = :parameter`) of a recorded monitor `name` along `branch` using
non-uniform three-point Lagrange finite differences on consecutive branch
points (exact for quadratic functions), returning a vector of the same length
as `branch`. At a fold where `dp/ds = 0`, `dΨ/dp` is `Inf` or `NaN` unless
`dΨ/ds = 0` simultaneously.

```jldoctest
julia> using WaveContinuation

julia> prob = ZeroProblem((u, p) -> [u[1] - p]; monitors = [MonitorFunction(:sq, (u, p) -> u[1]^2)]);

julia> br = continue_branch(prob, [0.0], 0.0, PALC(; step = 0.25, max_steps = 4));

julia> d = branch_derivative(br, :sq; wrt = :parameter);

julia> isapprox(d[3], 2 * br[3].parameter; atol = 1e-12)
true
```
"""
function branch_derivative(br::WaveBranch{T}, name::Symbol; wrt::Symbol = :arclength) where {T}
    wrt in (:arclength, :parameter) ||
        throw(ArgumentError(lazy"Got wrt = :$wrt. Choose :arclength or :parameter."))
    n = length(br)
    n >= 2 || throw(ArgumentError("Need at least two branch points to differentiate along a branch."))
    y = monitor_values(br, name)
    s = [pt.arclength for pt in br.points]
    dyds = _nonuniform_derivative(s, y)
    if wrt === :arclength
        return dyds
    end
    dpds = [pt.tangent_param for pt in br.points]
    return [dyds[i] / dpds[i] for i in 1:n]
end

# Exact 3-point Lagrange derivative on arbitrary strictly monotone nodes x.
function _nonuniform_derivative(x::AbstractVector{T}, y::AbstractVector{T}) where {T<:AbstractFloat}
    n = length(x)
    d = Vector{T}(undef, n)
    if n == 2
        slope = (y[2] - y[1]) / (x[2] - x[1])
        d[1] = slope
        d[2] = slope
        return d
    end
    for i in 1:n
        i1, i2, i3 = i == 1 ? (1, 2, 3) : (i == n ? (n - 2, n - 1, n) : (i - 1, i, i + 1))
        x1, x2, x3 = x[i1], x[i2], x[i3]
        xi = x[i]
        # Guard coincident nodes (e.g. inserted special points coinciding with a mesh point).
        if x2 == x1 || x3 == x2 || x3 == x1
            j_l = i > 1 && x[i] != x[i - 1] ? i - 1 : i
            j_r = i < n && x[i + 1] != x[i] ? i + 1 : i
            d[i] = j_r > j_l ? (y[j_r] - y[j_l]) / (x[j_r] - x[j_l]) : zero(T)
            continue
        end
        l1 = ((xi - x2) + (xi - x3)) / ((x1 - x2) * (x1 - x3))
        l2 = ((xi - x1) + (xi - x3)) / ((x2 - x1) * (x2 - x3))
        l3 = ((xi - x1) + (xi - x2)) / ((x3 - x1) * (x3 - x2))
        d[i] = y[i1] * l1 + y[i2] * l2 + y[i3] * l3
    end
    return d
end

"""
    turning_points(branch::WaveBranch, name::Symbol; prob = nothing)

Locate extrema of a recorded physical monitor `Ψ` (such as wave energy `ℋ` or
impulse `I`) where `dΨ/ds = 0` along `branch`.

In steep gravity water waves, stationary points of energy (`dE/ds = 0`) and
impulse (`dI/ds = 0`) mark superharmonic stability exchanges independently of
speed folds `dc/ds = 0`, following
[Longuet-Higgins and Fenton (1974)](@cite:Longuet-Higgins1974),
[Saffman (1985)](@cite:Saffman1985), pp. 169–174, and
[Tanaka (1986)](@cite:Tanaka1986), pp. 650–655. Returns a vector of
named tuples `(; index_bracket, arclength, parameter, value, d_param, kind)`
where `kind` is `:maximum` or `:minimum`.

```jldoctest
julia> using WaveContinuation

julia> prob = ZeroProblem((u, p) -> [u[1] - p];
                          monitors = [MonitorFunction(:energy, (u, p) -> 1 - (u[1] - 0.5)^2)]);

julia> br = continue_branch(prob, [0.0], 0.0, PALC(; step = 0.2, max_steps = 6));

julia> tps = turning_points(br, :energy);

julia> length(tps) == 1 && isapprox(tps[1].parameter, 0.5; atol = 0.05)
true
```
"""
function turning_points(br::WaveBranch{T}, name::Symbol) where {T}
    n = length(br)
    n < 3 && return NamedTuple[]
    y = monitor_values(br, name)
    s = [pt.arclength for pt in br.points]
    p = [pt.parameter for pt in br.points]
    dyds = _nonuniform_derivative(s, y)
    out = NamedTuple[]
    for i in 1:(n - 1)
        d1, d2 = dyds[i], dyds[i + 1]
        if (d1 > 0 && d2 <= 0) || (d1 < 0 && d2 >= 0)
            denom = d1 - d2
            θ = iszero(denom) ? T(0.5) : clamp(d1 / denom, zero(T), one(T))
            s_star = s[i] + θ * (s[i + 1] - s[i])
            p_star = p[i] + θ * (p[i + 1] - p[i])
            # Hermite cubic interpolation of y(s) on [s[i], s[i+1]].
            h = s[i + 1] - s[i]
            h00 = (1 + 2θ) * (1 - θ)^2
            h10 = θ * (1 - θ)^2
            h01 = θ^2 * (3 - 2θ)
            h11 = θ^2 * (θ - 1)
            y_star = h00 * y[i] + h10 * h * d1 + h01 * y[i + 1] + h11 * h * d2
            dpds_star = (1 - θ) * br.points[i].tangent_param + θ * br.points[i + 1].tangent_param
            kind = d1 > 0 ? :maximum : :minimum
            push!(out, (
                index_bracket = (i, i + 1),
                arclength = s_star,
                parameter = p_star,
                value = y_star,
                dpds = dpds_star,
                kind = kind,
            ))
        end
    end
    return out
end

"""
    energy_momentum_ratio(branch::WaveBranch; energy_name = :energy, momentum_name = :momentum)

Compute `(dE/ds, dI/ds, dE/dI, dE/dc, dI/dc)` along `branch` for recorded
energy and impulse monitors, facilitating verification of the Hamiltonian
water-wave identity `dE = c dI` (up to circulation terms for solitary waves,
see [Longuet-Higgins and Fenton (1974)](@cite:Longuet-Higgins1974), pp. 475–479,
and [Saffman (1985)](@cite:Saffman1985), pp. 171–173).

```jldoctest
julia> using WaveContinuation

julia> prob = ZeroProblem((u, p) -> [u[1] - p];
                          monitors = [MonitorFunction(:energy, (u, p) -> u[1]^2),
                                      MonitorFunction(:momentum, (u, p) -> 2u[1])]);

julia> br = continue_branch(prob, [0.5], 0.5, PALC(; step = 0.2, max_steps = 4));

julia> r = energy_momentum_ratio(br);

julia> isapprox(r.dEdI[3], br[3].parameter; atol = 1e-12)
true
```
"""
function energy_momentum_ratio(br::WaveBranch{T}; energy_name::Symbol = :energy,
                               momentum_name::Symbol = :momentum) where {T}
    dEds = branch_derivative(br, energy_name; wrt = :arclength)
    dIds = branch_derivative(br, momentum_name; wrt = :arclength)
    dpds = [pt.tangent_param for pt in br.points]
    dEdI = [dEds[i] / dIds[i] for i in eachindex(dEds)]
    dEdc = [dEds[i] / dpds[i] for i in eachindex(dEds)]
    dIdc = [dIds[i] / dpds[i] for i in eachindex(dIds)]
    return (; dEds, dIds, dEdI, dEdc, dIdc)
end
