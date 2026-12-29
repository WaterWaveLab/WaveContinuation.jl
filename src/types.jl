# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)

# Core data structures, continuation metrics, COCO-style staged ZeroProblem,
# MonitorFunction, symmetry freezer and Hamiltonian unfolding descriptors,
# and WaveBranch / BranchPoint / SpecialPoint / ANMArc containers.

"""
    AbstractContinuationMetric

Supertype for positive-definite inner-product metrics `⟨v, w⟩_W = vᵀ W w`
used to measure arclength, normalise tangents and formulate pseudo-arclength
hyperplanes, following [Keller (1986)](@cite:Keller1986), pp. 75–76, and
[Govaerts (2000)](@cite:Govaerts2000), p. 38, Eq. (2.29).

```jldoctest
julia> using WaveContinuation

julia> EuclideanMetric() isa AbstractContinuationMetric
true
```
"""
abstract type AbstractContinuationMetric end

"""
    EuclideanMetric(; state_weight = 1, param_weight = 1)

Define a scaled Euclidean inner product on augmented continuation vectors
`z = (u, p)`:

```text
⟨(u₁, p₁), (u₂, p₂)⟩ = state_weight * Re(u₁ ⋅ u₂) + param_weight * (p₁ * p₂).
```

Positive weights rescale physical state and parameter units into a
dimensionless arclength metric, following [Keller (1986)](@cite:Keller1986),
pp. 75–76, Eqs. (4.24)–(4.27), and [Govaerts (2000)](@cite:Govaerts2000),
p. 38, Eq. (2.29). Inner products are accumulated in at least
`WaterWaveBase.accumulator_precision(T)`.

```jldoctest
julia> using WaveContinuation

julia> m = EuclideanMetric(state_weight = 0.5, param_weight = 1.0);

julia> metric_dot(m, [2.0, 0.0], 1.0, [2.0, 0.0], 3.0)
5.0
```
"""
struct EuclideanMetric{W<:Real} <: AbstractContinuationMetric
    state_weight::W
    param_weight::W
    function EuclideanMetric(state_weight::Real, param_weight::Real)
        _check_positive_weight("state_weight", state_weight)
        _check_positive_weight("param_weight", param_weight)
        W = promote_type(typeof(state_weight), typeof(param_weight))
        return new{W}(W(state_weight), W(param_weight))
    end
end
EuclideanMetric(; state_weight::Real = 1, param_weight::Real = 1) =
    EuclideanMetric(state_weight, param_weight)

"""
    WeightedMetric(state_weights; param_weight = 1)

Define a diagonal quadrature-weighted inner product on augmented continuation
vectors `z = (u, p)`:

```text
⟨(u₁, p₁), (u₂, p₂)⟩_W = ∑_i state_weights[i] * Re(conj(u₁[i]) * u₂[i]) + param_weight * p₁ * p₂.
```

All entries of `state_weights` and `param_weight` must be finite and strictly
positive. Mesh-weighted inner products keep pseudo-arclength steps independent
of spatial grid refinement, following [Keller (1986)](@cite:Keller1986),
pp. 75–76, Eqs. (4.24)–(4.27).

```jldoctest
julia> using WaveContinuation

julia> m = WeightedMetric([0.25, 0.5, 0.25]; param_weight = 1.0);

julia> metric_norm(m, [2.0, 2.0, 2.0], 0.0)
2.0
```
"""
struct WeightedMetric{V<:AbstractVector{<:Real}, W<:Real} <: AbstractContinuationMetric
    state_weights::V
    param_weight::W
    function WeightedMetric(state_weights::AbstractVector{<:Real}, param_weight::Real)
        isempty(state_weights) &&
            throw(ArgumentError("Got empty state_weights. Supply at least one positive weight."))
        for (i, w) in pairs(state_weights)
            _check_positive_weight("state_weights[$i]", w)
        end
        _check_positive_weight("param_weight", param_weight)
        W = promote_type(eltype(state_weights), typeof(param_weight))
        ws = collect(W, state_weights)
        return new{typeof(ws), W}(ws, W(param_weight))
    end
end
WeightedMetric(state_weights::AbstractVector{<:Real}; param_weight::Real = 1) =
    WeightedMetric(state_weights, param_weight)

function _check_positive_weight(name::AbstractString, x::Real)
    x isa Bool && throw(ArgumentError(lazy"Got $name = $x (Bool). Give a finite positive number."))
    isfinite(x) && x > 0 ||
        throw(ArgumentError(lazy"Got $name = $x. Give a finite positive number."))
    return x
end

function _check_real_scalar(name::AbstractString, x::Real)
    x isa Bool && throw(ArgumentError(lazy"Got $name = $x (Bool). Give a finite real number."))
    isfinite(x) || throw(ArgumentError(lazy"Got $name = $x. Give a finite real number."))
    return x
end

function _check_positive_int(name::AbstractString, n::Integer; min_val::Integer = 1)
    n isa Bool && throw(ArgumentError(lazy"Got $name = $n (Bool). Give an integer ⩾ $min_val."))
    n >= min_val || throw(ArgumentError(lazy"Got $name = $n. Give an integer ⩾ $min_val."))
    return Int(n)
end

@inline _acc_type(::Type{T}) where {T<:AbstractFloat} = accumulator_precision(T)
@inline _acc_type(::Type{Complex{T}}) where {T<:AbstractFloat} = accumulator_precision(T)
@inline _acc_type(::Type{T}) where {T<:Real} = accumulator_precision(float(T))
@inline _real_pair(::Type{A}, x, y) where {A} =
    A(real(x)) * A(real(y)) + A(imag(x)) * A(imag(y))

"""
    metric_dot(metric, u₁, p₁, u₂, p₂)
    metric_dot(metric, u₁, u₂)

Compute the inner product `⟨(u₁, p₁), (u₂, p₂)⟩_W` (or the state-only pairing
`⟨u₁, u₂⟩_Q` when parameters are omitted) in `WaterWaveBase.accumulator_precision`.
For complex vectors the real part `Re(u₁* W u₂)` is returned so continuation
hyperplanes remain real-valued.

```jldoctest
julia> using WaveContinuation

julia> metric_dot(EuclideanMetric(), [1.0, 2.0], 3.0, [4.0, -1.0], 2.0)
8.0

julia> metric_dot(EuclideanMetric(), [1+2im], [2+3im])
8.0

julia> metric_dot(WeightedMetric([3]), [1+2im], [2+3im])
24.0
```
"""
function metric_dot(m::EuclideanMetric, u1::AbstractVector, p1::Real,
                    u2::AbstractVector, p2::Real)
    T = promote_type(real(eltype(u1)), real(eltype(u2)), typeof(p1), typeof(p2), typeof(m.state_weight))
    A = _acc_type(T)
    return _metric_state_dot(m, u1, u2, A) + A(m.param_weight) * A(p1) * A(p2)
end

function metric_dot(m::EuclideanMetric, u1::AbstractVector, u2::AbstractVector)
    T = promote_type(real(eltype(u1)), real(eltype(u2)), typeof(m.state_weight))
    return _metric_state_dot(m, u1, u2, _acc_type(T))
end

function _metric_state_dot(m::EuclideanMetric, u1, u2, ::Type{A}) where {A}
    length(u1) == length(u2) ||
        throw(DimensionMismatch(lazy"State vectors have lengths $(length(u1)) and $(length(u2))."))
    acc = zero(A)
    @inbounds for i in eachindex(u1, u2)
        acc += _real_pair(A, u1[i], u2[i])
    end
    return A(m.state_weight) * acc
end

function metric_dot(m::WeightedMetric, u1::AbstractVector, p1::Real,
                    u2::AbstractVector, p2::Real)
    T = promote_type(real(eltype(u1)), real(eltype(u2)), typeof(p1), typeof(p2), eltype(m.state_weights))
    A = _acc_type(T)
    return _metric_state_dot(m, u1, u2, A) + A(m.param_weight) * A(p1) * A(p2)
end

function metric_dot(m::WeightedMetric, u1::AbstractVector, u2::AbstractVector)
    T = promote_type(real(eltype(u1)), real(eltype(u2)), eltype(m.state_weights))
    return _metric_state_dot(m, u1, u2, _acc_type(T))
end

function _metric_state_dot(m::WeightedMetric, u1, u2, ::Type{A}) where {A}
    n = length(u1)
    n == length(u2) == length(m.state_weights) ||
        throw(DimensionMismatch(lazy"State lengths ($n, $(length(u2))) must match metric weight length $(length(m.state_weights))."))
    acc = zero(A)
    @inbounds for i in eachindex(u1, u2, m.state_weights)
        acc += A(m.state_weights[i]) * _real_pair(A, u1[i], u2[i])
    end
    return acc
end

"""
    metric_norm(metric, u, p)
    metric_norm(metric, u)

Return the metric norm `√⟨(u, p), (u, p)⟩_W` (or `√⟨u, u⟩_Q` without `p`)
accumulated in `WaterWaveBase.accumulator_precision`.

```jldoctest
julia> using WaveContinuation

julia> metric_norm(EuclideanMetric(), [3.0, 4.0], 0.0)
5.0
```
"""
metric_norm(m::AbstractContinuationMetric, u::AbstractVector, p::Real) =
    sqrt(max(zero(float(promote_type(real(eltype(u)), typeof(p)))), metric_dot(m, u, p, u, p)))

metric_norm(m::AbstractContinuationMetric, u::AbstractVector) =
    sqrt(max(zero(float(real(eltype(u)))), metric_dot(m, u, u)))

# Return the covector (W_u * u, w_p * p) representing the linear functional v -> ⟨(u, p), v⟩_W.
function metric_covector(m::EuclideanMetric, u::AbstractVector{T}, p::T) where {T<:AbstractFloat}
    return (T(m.state_weight) .* u, T(m.param_weight) * p)
end
function metric_covector(m::WeightedMetric, u::AbstractVector{T}, p::T) where {T<:AbstractFloat}
    length(u) == length(m.state_weights) ||
        throw(DimensionMismatch(lazy"State length $(length(u)) does not match metric weight length $(length(m.state_weights))."))
    return (T.(m.state_weights) .* u, T(m.param_weight) * p)
end
function metric_state_covector(m::EuclideanMetric, u::AbstractVector{T}) where {T<:AbstractFloat}
    return T(m.state_weight) .* u
end
function metric_state_covector(m::WeightedMetric, u::AbstractVector{T}) where {T<:AbstractFloat}
    length(u) == length(m.state_weights) ||
        throw(DimensionMismatch(lazy"State length $(length(u)) does not match metric weight length $(length(m.state_weights))."))
    return T.(m.state_weights) .* u
end

# ---------------------------------------------------------------------------
# COCO-style MonitorFunction, SymmetryFreezer, HamiltonianUnfolding, ZeroProblem
# ---------------------------------------------------------------------------

"""
    MonitorFunction(name, func; derivative = nothing, active = true,
                    target = nothing, event = :none, levels = Float64[])

Represent a scalar continuation monitor `Ψ(u, p)` following the staged
architecture of [Dankowicz and Schilder (2013)](@cite:Dankowicz2013),
pp. 23–26, 30–31, and Chapter 15, pp. 385–398.

When `active = true`, `Ψ(u, p)` is evaluated and recorded along the branch.
When `active = false`, `Ψ(u, p) − target = 0` is appended as an equality
constraint to the zero problem (reducing the free continuation dimension by
one). Setting `event` to `:boundary`, `:terminal`, or `:special` together with
a vector of target `levels` triggers event handling when `Ψ(u, p) − level`
changes sign: `:boundary` locates the crossing and clips the branch there,
`:terminal` keeps the last accepted point, marks the segment invalid, and
stops without locating the zero, and `:special` locates and records the
crossing while continuing along the branch.

```jldoctest
julia> using WaveContinuation

julia> m = MonitorFunction(:amplitude, (u, p) -> maximum(abs, u); event = :special, levels = [0.5, 1.0]);

julia> (m.name, m.active, m.event, length(m.levels))
(:amplitude, true, :special, 2)
```
"""
struct MonitorFunction{F, DF, Tgt, Lv<:AbstractVector}
    name::Symbol
    func::F
    derivative::DF
    active::Bool
    target::Tgt
    event::Symbol
    levels::Lv
    function MonitorFunction(name::Symbol, func::F, derivative::DF,
                             active::Bool, target::Tgt, event::Symbol,
                             levels::Lv) where {F, DF, Tgt, Lv<:AbstractVector}
        event in (:none, :boundary, :terminal, :special) ||
            throw(ArgumentError(lazy"Got event = :$event. Choose :none, :boundary, :terminal or :special."))
        if !active
            isnothing(target) &&
                throw(ArgumentError(lazy"Inactive monitor :$name requires a finite numeric target."))
            _check_real_scalar("target", target)
        elseif !isnothing(target)
            _check_real_scalar("target", target)
        end
        for (i, lv) in pairs(levels)
            _check_real_scalar("levels[$i]", lv)
        end
        if event !== :none && isempty(levels)
            throw(ArgumentError(lazy"Monitor :$name has event = :$event but an empty levels list. Supply at least one target level."))
        end
        return new{F, DF, Tgt, Lv}(name, func, derivative, active, target, event, levels)
    end
end

function MonitorFunction(name::Symbol, func; derivative = nothing, active::Bool = true,
                         target = nothing, event::Symbol = :none, levels = Float64[])
    lv = levels isa Real ? [levels] : collect(levels)
    return MonitorFunction(name, func, derivative, active, target, event, lv)
end

"""
    SymmetryFreezer(symmetries, reference; generators = nothing, metric = EuclideanMetric(),
                    speed_names = nothing, derivative_generators = nothing)

Configure continuous symmetry freezing following
[Beyn and Thümmler (2004)](@cite:Beyn2004) and
[Beyn et al. (2014)](@cite:Beyn2014a), pp. 105–107 and 114–115, Eqs. (52)–(60)
and (71)–(77), aligned with `WaterWaveBase.AbstractSymmetry`.

For each continuous symmetry generator `T_j(v)` (dimension `m` in total), the
frozen steady equation adds `m` real wave-speed unknowns `c = (c₁, …, c_m)` to
the residual `R₁(v, c, p) = Φ(v, p) − ∑_j c_j T_j(v) = 0` and appends `m`
fixed-template phase equations `R₂(v)_j = ⟨v − v_ref, T_j(v_ref)⟩_Q = 0`.
Pass explicit `generators` functions `v -> T_j(v)` (and optionally
`derivative_generators` as a tuple of directional-derivative callbacks
`(v, dv) -> dT_j(v)[dv]`) or supply a `WaterWaveBase` problem defining
`WaterWaveBase.symmetry_generator`. Continuous symmetry tags imported from
`WaterWaveBase` are `Translation1D()`, `Translation2D()`, `PhaseRotation()`,
and `GalileanBoost()`. Pass `speed_names` (a collection of `m` unique `Symbol`s,
defaulting to `[:wave_speed]` or `[:wave_speed_1, …]`) to name the drift-speed
entries reported by [`evaluate_monitors`](@ref). When a problem factory
depends on `p`, the parameter column includes centred differences of the
generators at both the current profile and the fixed template.

```jldoctest
julia> using WaveContinuation, WaterWaveBase

julia> ref = [1.0, 0.0];

julia> fz = SymmetryFreezer((PhaseRotation(),), ref; generators = (v -> [-v[2], v[1]],));

julia> length(fz.symmetries)
1
```
"""
struct SymmetryFreezer{S<:Tuple, R<:AbstractVector, G, DG, M<:AbstractContinuationMetric}
    symmetries::S
    reference::R
    generators::G
    derivative_generators::DG
    metric::M
    speed_names::Vector{Symbol}
    function SymmetryFreezer(symmetries::Tuple, reference::AbstractVector,
                             generators, derivative_generators,
                             metric::AbstractContinuationMetric,
                             speed_names::Vector{Symbol})
        isempty(symmetries) &&
            throw(ArgumentError("Got empty symmetries tuple. Supply at least one continuous symmetry."))
        isempty(reference) &&
            throw(ArgumentError("Got empty reference profile for SymmetryFreezer."))
        all(isfinite, reference) ||
            throw(ArgumentError("Reference profile for SymmetryFreezer must contain only finite entries."))
        total_dim = 0
        for s in symmetries
            if s isa DiscreteSymmetry
                throw(ArgumentError(lazy"Discrete symmetry $s has no continuous group parameter and cannot be frozen with a phase condition."))
            elseif s isa ContinuousSymmetry
                total_dim += symmetry_dimension(s)
            else
                throw(ArgumentError(lazy"Got unsupported symmetry descriptor $s. Pass a WaterWaveBase.ContinuousSymmetry."))
            end
        end
        if !isnothing(generators)
            length(generators) == total_dim ||
                throw(DimensionMismatch(lazy"Expected $total_dim symmetry generator function(s), got $(length(generators))."))
        end
        if !isnothing(derivative_generators)
            length(derivative_generators) == total_dim ||
                throw(DimensionMismatch(lazy"Expected $total_dim generator derivative function(s), got $(length(derivative_generators))."))
        end
        length(speed_names) == total_dim ||
            throw(DimensionMismatch(lazy"Expected $total_dim speed name(s), got $(length(speed_names))."))
        allunique(speed_names) ||
            throw(ArgumentError(lazy"Speed names must be unique, got $speed_names."))
        return new{typeof(symmetries), typeof(reference), typeof(generators),
                   typeof(derivative_generators), typeof(metric)}(
            symmetries, copy(reference), generators, derivative_generators, metric, speed_names)
    end
end

function SymmetryFreezer(symmetries::Tuple, reference::AbstractVector;
                         generators = nothing, derivative_generators = nothing,
                         metric::AbstractContinuationMetric = EuclideanMetric(),
                         speed_names = nothing)
    total_dim = sum(s isa ContinuousSymmetry ? symmetry_dimension(s) : 0 for s in symmetries; init = 0)
    names = if isnothing(speed_names)
        total_dim == 1 ? [:wave_speed] : [Symbol(:wave_speed_, j) for j in 1:total_dim]
    else
        collect(Symbol, speed_names)
    end
    gens = isnothing(generators) ? nothing : Tuple(generators)
    dgens = isnothing(derivative_generators) ? nothing : Tuple(derivative_generators)
    return SymmetryFreezer(symmetries, reference, gens, dgens, metric, names)
end

"""
    HamiltonianUnfolding(gradients; hessian_actions = nothing, names = nothing,
                         invariants = nothing)

Configure Muñoz-Almaraz–Doedel conservative unfolding following
[Muñoz-Almaraz et al. (2003)](@cite:Munoz-Almaraz2003) and
[Galán-Vioque and Vanderbauwhede in Krauskopf et al. (2007)](@cite:Krauskopf2007),
Chapter 9, pp. 272–274 and 282–287, Eqs. (9.1)–(9.3) and (9.15)–(9.23).

Each gradient function `g_j(u, p)` (the gradient `∇F_j` of a first integral
`F_j`) adds one artificial scalar unfolding unknown `α_j` and contributes
`+ α_j g_j(u, p)` to the residual so that regular conservative families remain
transverse and invertible while `α_j = 0` on every exact solution branch.
Optional `hessian_actions` supplies a tuple of directional-derivative callbacks
`(u, p, vu, vp) -> d(g_j)(u, p)[vu, vp]`, optional `invariants` supplies a
matching tuple of scalar callbacks `(u, p) -> F_j(u, p)`, and `names` gives
the `Symbol` names of the unfolding unknowns in `evaluate_monitors` (defaulting
to `[:unfolding]` or `[:unfolding_1, …]`).

```jldoctest
julia> using WaveContinuation

julia> ufld = HamiltonianUnfolding(((u, p) -> u,); names = [:alpha]);

julia> ufld.names
1-element Vector{Symbol}:
 :alpha
```
"""
struct HamiltonianUnfolding{G<:Tuple, H, I}
    gradients::G
    hessian_actions::H
    invariants::I
    names::Vector{Symbol}
    function HamiltonianUnfolding(gradients::Tuple, hessian_actions, invariants, names::Vector{Symbol})
        isempty(gradients) &&
            throw(ArgumentError("Got empty gradients tuple. Supply at least one first-integral gradient."))
        m = length(gradients)
        if !isnothing(hessian_actions) && length(hessian_actions) != m
            throw(DimensionMismatch(lazy"Expected $m Hessian-action function(s), got $(length(hessian_actions))."))
        end
        if !isnothing(invariants) && length(invariants) != m
            throw(DimensionMismatch(lazy"Expected $m invariant function(s), got $(length(invariants))."))
        end
        length(names) == m ||
            throw(DimensionMismatch(lazy"Expected $m unfolding parameter name(s), got $(length(names))."))
        allunique(names) ||
            throw(ArgumentError(lazy"Unfolding parameter names must be unique, got $names."))
        return new{typeof(gradients), typeof(hessian_actions), typeof(invariants)}(
            gradients, hessian_actions, invariants, names)
    end
end

function HamiltonianUnfolding(gradients; hessian_actions = nothing, invariants = nothing, names = nothing)
    gs = gradients isa Tuple ? gradients : (gradients,)
    m = length(gs)
    nms = if isnothing(names)
        m == 1 ? [:unfolding] : [Symbol(:unfolding_, j) for j in 1:m]
    else
        collect(Symbol, names)
    end
    hs = isnothing(hessian_actions) ? nothing : (hessian_actions isa Tuple ? hessian_actions : (hessian_actions,))
    invs = isnothing(invariants) ? nothing : (invariants isa Tuple ? invariants : (invariants,))
    return HamiltonianUnfolding(gs, hs, invs, nms)
end

"""
    ZeroProblem(residual; jacobian = nothing, jvp = nothing, adjoint_jvp = nothing,
                taylor = nothing, parameter_name = :p, monitors = MonitorFunction[],
                symmetry_freezer = nothing, unfolding = nothing,
                metric = EuclideanMetric(), problem_factory = nothing)

Define a parameter-dependent nonlinear zero problem `Φ(u, p) = 0` in the staged
style of [Dankowicz and Schilder (2013)](@cite:Dankowicz2013), Chapters 2–5,
combining base equations `Φ`, active and inactive [`MonitorFunction`](@ref)
constraints, optional [`SymmetryFreezer`](@ref) phase conditions, and optional
[`HamiltonianUnfolding`](@ref) terms.

Supply `residual(u, p)` returning a vector in `ℝ^M`, or pass a
`WaterWaveBase` problem factory `p -> prob` via `ZeroProblem(; problem_factory = ...)`
to dispatch automatically onto `WaterWaveBase.residual`,
`WaterWaveBase.jacobian_action`, `WaterWaveBase.adjoint_action`, and
`WaterWaveBase.taylor_jet`.

Optional derivative callbacks:
- `jacobian(u, p)` returning `(J_u, J_p)` (an `M × N` matrix and length-`M` vector);
- `jvp(u, p, v, μ)` returning `J_u v + J_p μ` without forming a matrix;
- `adjoint_jvp(u, p, w)` returning `(J_uᵀ w, J_p ⋅ w)`;
- `taylor(u_series, p_series)` returning the tuple of Taylor coefficients of `Φ`.

```jldoctest
julia> using WaveContinuation

julia> prob = ZeroProblem((u, p) -> [u[1]^2 - p];
                          jacobian = (u, p) -> (reshape([2u[1]], 1, 1), [-one(p)]));

julia> prob.parameter_name
:p
```
"""
struct ZeroProblem{F, J, JVP, ADJ, TJ, M<:AbstractContinuationMetric, SF, UF, PF}
    residual::F
    jacobian::J
    jvp::JVP
    adjoint_jvp::ADJ
    taylor::TJ
    parameter_name::Symbol
    monitors::Vector{MonitorFunction}
    symmetry_freezer::SF
    unfolding::UF
    metric::M
    problem_factory::PF
    function ZeroProblem(residual::F, jacobian::J, jvp::JVP, adjoint_jvp::ADJ, taylor::TJ,
                         parameter_name::Symbol, monitors::Vector{MonitorFunction},
                         symmetry_freezer::SF, unfolding::UF, metric::M,
                         problem_factory::PF) where {F, J, JVP, ADJ, TJ, M<:AbstractContinuationMetric, SF, UF, PF}
        seen = Set{Symbol}([parameter_name])
        for mon in monitors
            mon.name in seen &&
                throw(ArgumentError(lazy"Duplicate monitor or parameter name :$(mon.name). Choose unique identifiers."))
            push!(seen, mon.name)
        end
        if !isnothing(symmetry_freezer)
            for nm in symmetry_freezer.speed_names
                nm in seen &&
                    throw(ArgumentError(lazy"Speed name :$nm collides with an existing parameter or monitor name."))
                push!(seen, nm)
            end
        end
        if !isnothing(unfolding)
            for nm in unfolding.names
                nm in seen &&
                    throw(ArgumentError(lazy"Unfolding name :$nm collides with an existing parameter or monitor name."))
                push!(seen, nm)
            end
        end
        return new{F, J, JVP, ADJ, TJ, M, SF, UF, PF}(
            residual, jacobian, jvp, adjoint_jvp, taylor,
            parameter_name, copy(monitors), symmetry_freezer, unfolding, metric, problem_factory)
    end
end

function ZeroProblem(residual; jacobian = nothing, jvp = nothing, adjoint_jvp = nothing,
                     taylor = nothing, parameter_name::Symbol = :p,
                     monitors::AbstractVector{<:MonitorFunction} = MonitorFunction[],
                     symmetry_freezer = nothing, unfolding = nothing,
                     metric::AbstractContinuationMetric = EuclideanMetric(),
                     problem_factory = nothing)
    mons = MonitorFunction[m for m in monitors]
    return ZeroProblem(residual, jacobian, jvp, adjoint_jvp, taylor,
                       parameter_name, mons, symmetry_freezer, unfolding, metric, problem_factory)
end

"""
    ZeroProblem(; problem_factory, parameter_derivative = nothing, kwargs...)

Construct a [`ZeroProblem`](@ref) directly from a `WaterWaveBase` problem
factory `p -> wave_problem`, dispatching residual evaluation onto
`WaterWaveBase.residual`, directional derivatives onto
`WaterWaveBase.jacobian_action`, adjoints onto `WaterWaveBase.adjoint_action`,
and Taylor jets onto `WaterWaveBase.taylor_jet`.
"""
function ZeroProblem(; problem_factory, parameter_derivative = nothing,
                     jacobian = nothing, jvp = nothing, adjoint_jvp = nothing,
                     taylor = nothing, parameter_name::Symbol = :p,
                     monitors::AbstractVector{<:MonitorFunction} = MonitorFunction[],
                     symmetry_freezer = nothing, unfolding = nothing,
                     metric::AbstractContinuationMetric = EuclideanMetric())
    res_fn = (u, p) -> collect(WaterWaveBase.residual(problem_factory(p), u))
    jvp_fn = if !isnothing(jvp)
        jvp
    else
        (u, p, v, μ) -> begin
            wp = problem_factory(p)
            ju_v = collect(WaterWaveBase.jacobian_action(wp, u, v))
            if iszero(μ)
                return ju_v
            end
            jp = if !isnothing(parameter_derivative)
                collect(parameter_derivative(u, p))
            else
                _fd_param_derivative(res_fn, u, p)
            end
            return ju_v .+ μ .* jp
        end
    end
    adj_fn = if !isnothing(adjoint_jvp)
        adjoint_jvp
    else
        (u, p, w) -> begin
            wp = problem_factory(p)
            adj_u = collect(WaterWaveBase.adjoint_action(wp, u, w))
            jp = if !isnothing(parameter_derivative)
                collect(parameter_derivative(u, p))
            else
                _fd_param_derivative(res_fn, u, p)
            end
            return (adj_u, dot(jp, w))
        end
    end
    return ZeroProblem(res_fn, jacobian, jvp_fn, adj_fn, taylor,
                       parameter_name, MonitorFunction[m for m in monitors],
                       symmetry_freezer, unfolding, metric, problem_factory)
end

# Staged problem combinators (Dankowicz and Schilder 2013, Chapters 2–5).

"""
    add_monitor(prob::ZeroProblem, monitor::MonitorFunction)
    add_monitor(prob::ZeroProblem, name::Symbol, func; kwargs...)

Return a new [`ZeroProblem`](@ref) with `monitor` appended to its staged
monitor list without mutating `prob`, following
[Dankowicz and Schilder (2013)](@cite:Dankowicz2013), pp. 42–50.

```jldoctest
julia> using WaveContinuation

julia> p0 = ZeroProblem((u, p) -> [u[1]^2 - p]);

julia> p1 = add_monitor(p0, :norm_u, (u, p) -> abs(u[1]));

julia> length(p1.monitors)
1
```
"""
function add_monitor(prob::ZeroProblem, mon::MonitorFunction)
    mons = copy(prob.monitors)
    push!(mons, mon)
    return ZeroProblem(prob.residual, prob.jacobian, prob.jvp, prob.adjoint_jvp, prob.taylor,
                       prob.parameter_name, mons, prob.symmetry_freezer, prob.unfolding,
                       prob.metric, prob.problem_factory)
end
add_monitor(prob::ZeroProblem, name::Symbol, func; kwargs...) =
    add_monitor(prob, MonitorFunction(name, func; kwargs...))

"""
    fix_monitor(prob::ZeroProblem, name::Symbol, target::Real)

Return a new [`ZeroProblem`](@ref) in which the named monitor is marked
inactive with equality constraint `Ψ(u, p) − target = 0`, reducing the free
continuation dimension by one ([Dankowicz and Schilder (2013)](@cite:Dankowicz2013),
pp. 23–26, Example 2.1).

```jldoctest
julia> using WaveContinuation

julia> p0 = ZeroProblem((u, p) -> [u[1]^2 + (u[2] - 1)^2 - 1];
                        monitors = [MonitorFunction(:r2, (u, p) -> u[1]^2 + u[2]^2)]);

julia> p1 = fix_monitor(p0, :r2, 2.0);

julia> p1.monitors[1].active, p1.monitors[1].target
(false, 2.0)
```
"""
function fix_monitor(prob::ZeroProblem, name::Symbol, target::Real)
    _check_real_scalar("target", target)
    idx = findfirst(m -> m.name === name, prob.monitors)
    isnothing(idx) && throw(ArgumentError(lazy"Monitor :$name not found in ZeroProblem."))
    old = prob.monitors[idx]
    mons = copy(prob.monitors)
    mons[idx] = MonitorFunction(old.name, old.func, old.derivative, false, target, old.event, old.levels)
    return ZeroProblem(prob.residual, prob.jacobian, prob.jvp, prob.adjoint_jvp, prob.taylor,
                       prob.parameter_name, mons, prob.symmetry_freezer, prob.unfolding,
                       prob.metric, prob.problem_factory)
end

"""
    activate_monitor(prob::ZeroProblem, name::Symbol)

Return a new [`ZeroProblem`](@ref) in which the named monitor is released to
be active (no longer imposed as an equality constraint), increasing the free
continuation dimension by one ([Dankowicz and Schilder (2013)](@cite:Dankowicz2013),
pp. 23–26, Example 2.1).

```jldoctest
julia> using WaveContinuation

julia> p0 = ZeroProblem((u, p) -> [u[1]^2 + (u[2] - 1)^2 - 1];
                        monitors = [MonitorFunction(:r2, (u, p) -> u[1]^2 + u[2]^2; active = false, target = 2.0)]);

julia> p1 = activate_monitor(p0, :r2);

julia> p1.monitors[1].active
true
```
"""
function activate_monitor(prob::ZeroProblem, name::Symbol)
    idx = findfirst(m -> m.name === name, prob.monitors)
    isnothing(idx) && throw(ArgumentError(lazy"Monitor :$name not found in ZeroProblem."))
    old = prob.monitors[idx]
    mons = copy(prob.monitors)
    mons[idx] = MonitorFunction(old.name, old.func, old.derivative, true, old.target, old.event, old.levels)
    return ZeroProblem(prob.residual, prob.jacobian, prob.jvp, prob.adjoint_jvp, prob.taylor,
                       prob.parameter_name, mons, prob.symmetry_freezer, prob.unfolding,
                       prob.metric, prob.problem_factory)
end

"""
    freeze_symmetry(prob::ZeroProblem, freezer::SymmetryFreezer)

Return a new [`ZeroProblem`](@ref) augmented with the continuous symmetry
freezing equations of `freezer` ([Beyn et al. (2014)](@cite:Beyn2014a),
pp. 105–107 and 114–115).

```jldoctest
julia> using WaveContinuation, WaterWaveBase

julia> p0 = ZeroProblem((u, p) -> [u[1] - p, u[2]]);

julia> fz = SymmetryFreezer((PhaseRotation(),), [1.0, 0.0]; generators = (v -> [-v[2], v[1]],));

julia> p1 = freeze_symmetry(p0, fz);

julia> !isnothing(p1.symmetry_freezer)
true
```
"""
function freeze_symmetry(prob::ZeroProblem, freezer::SymmetryFreezer)
    return ZeroProblem(prob.residual, prob.jacobian, prob.jvp, prob.adjoint_jvp, prob.taylor,
                       prob.parameter_name, prob.monitors, freezer, prob.unfolding,
                       prob.metric, prob.problem_factory)
end

"""
    unfold_hamiltonian(prob::ZeroProblem, unfolding::HamiltonianUnfolding)

Return a new [`ZeroProblem`](@ref) augmented with the conservative unfolding
terms `∑ α_j ∇F_j(u, p)` of `unfolding`
([Muñoz-Almaraz et al. (2003)](@cite:Munoz-Almaraz2003);
[Krauskopf et al. (2007)](@cite:Krauskopf2007), Chapter 9, pp. 272–274).

```jldoctest
julia> using WaveContinuation

julia> p0 = ZeroProblem((u, p) -> [-u[2], u[1]]);

julia> p1 = unfold_hamiltonian(p0, HamiltonianUnfolding(((u, p) -> u,)));

julia> !isnothing(p1.unfolding)
true
```
"""
function unfold_hamiltonian(prob::ZeroProblem, unfolding::HamiltonianUnfolding)
    return ZeroProblem(prob.residual, prob.jacobian, prob.jvp, prob.adjoint_jvp, prob.taylor,
                       prob.parameter_name, prob.monitors, prob.symmetry_freezer, unfolding,
                       prob.metric, prob.problem_factory)
end

"""
    glue_problems(problems::Tuple, dims::Tuple{Vararg{Int}};
                  glue = nothing, glue_jacobian = nothing,
                  parameter_name = :p, metric = EuclideanMetric())

Compose subproblems sharing one parameter `p`. Supply each base state length
in `dims`. Each subproblem occupies one contiguous slice containing its base
state, symmetry speeds and unfolding coefficients, in that order. Its phase
equations and fixed monitors stay in the residual. Append optional coupling
equations `glue(u, p)` on the entire packed state and supply their derivative
as `glue_jacobian(u, p) = (A, b)` or use centred differences. See the staged
architecture of [Dankowicz and Schilder (2013)](@cite:Dankowicz2013),
pp. 57 and 95–100, Eqs. (5.1)–(5.17).

```jldoctest
julia> using WaveContinuation

julia> p1 = ZeroProblem((u, p) -> [u[1]^2 - p]);

julia> p2 = ZeroProblem((u, p) -> [u[1] - p]);

julia> pg = glue_problems((p1, p2), (1, 1));

julia> evaluate_residual(pg, [2.0, 4.0], 4.0)
2-element Vector{Float64}:
 0.0
 0.0

julia> pinned = fix_monitor(add_monitor(p1, :height, (u, p) -> u[1]), :height, 1.0);

julia> pg = glue_problems((pinned, p2), (1, 1));

julia> evaluate_residual(pg, [2.0, 4.0], 4.0) == [0.0, 1.0, 0.0]
true
```
"""
function glue_problems(problems::Tuple, dims::Tuple{Vararg{Int}};
                       glue = nothing, glue_jacobian = nothing,
                       parameter_name::Symbol = :p,
                       metric::AbstractContinuationMetric = EuclideanMetric())
    k = length(problems)
    k >= 1 || throw(ArgumentError("Supply at least one subproblem to glue_problems."))
    length(dims) == k ||
        throw(DimensionMismatch(lazy"Got $k subproblems and $(length(dims)) state dimensions."))
    all(d -> d >= 1, dims) ||
        throw(ArgumentError(lazy"Every subproblem state dimension must be ⩾ 1, got $dims."))
    isnothing(glue) && !isnothing(glue_jacobian) &&
        throw(ArgumentError("Supply glue when specifying glue_jacobian."))

    widths = map(problems, dims) do sub, n
        n + n_symmetry_speeds(sub) + n_unfolding_params(sub)
    end
    ends = cumsum(collect(widths))
    ranges = ntuple(i -> (ends[i] - widths[i] + 1):ends[i], k)
    N = last(ends)
    function check_length(u)
        length(u) == N ||
            throw(DimensionMismatch(lazy"Expected $N entries in the glued state, got $(length(u))."))
    end

    function res_fn(u, p)
        check_length(u)
        parts = map(problems, ranges) do sub, cols
            evaluate_residual(sub, view(u, cols), p)
        end
        return isnothing(glue) ? vcat(parts...) : vcat(parts..., glue(u, p))
    end

    function coupling_jacobian(u, p)
        isnothing(glue_jacobian) && return _fd_jacobian(glue, u, p)
        A, b = glue_jacobian(u, p)
        size(A) == (length(b), N) ||
            throw(DimensionMismatch("The coupling Jacobian must have one column per state entry and one row per parameter derivative."))
        length(b) == length(glue(u, p)) ||
            throw(DimensionMismatch("The coupling Jacobian and residual must have the same number of rows."))
        return A, b
    end

    function jac_fn(u, p)
        check_length(u)
        blocks = map(problems, ranges) do sub, cols
            Ai, bi = evaluate_jacobian(sub, view(u, cols), p)
            size(Ai) == (length(bi), length(cols)) ||
                throw(DimensionMismatch("A staged Jacobian does not match its parameter column or state slice."))
            (Ai, bi)
        end
        coupling = isnothing(glue) ? nothing : coupling_jacobian(u, p)
        rows = sum(block -> length(last(block)), blocks)
        total = rows + (isnothing(coupling) ? 0 : length(last(coupling)))
        T = promote_type(eltype(u), typeof(p))
        A = zeros(T, total, N)
        b = Vector{T}(undef, total)
        offset = 0
        for (cols, (Ai, bi)) in zip(ranges, blocks)
            idx = (offset + 1):(offset + length(bi))
            A[idx, cols] .= Ai
            b[idx] .= bi
            offset += length(bi)
        end
        if !isnothing(coupling)
            Ag, bg = coupling
            A[rows+1:end, :] .= Ag
            b[rows+1:end] .= bg
        end
        return A, b
    end

    function jvp_fn(u, p, v, μ)
        check_length(u)
        check_length(v)
        parts = map(problems, ranges) do sub, cols
            evaluate_jvp(sub, view(u, cols), p, view(v, cols), μ)
        end
        isnothing(glue) && return vcat(parts...)
        if isnothing(glue_jacobian)
            return vcat(parts..., _fd_directional(glue, u, p, v, μ))
        end
        Ag, bg = coupling_jacobian(u, p)
        return vcat(parts..., Ag * v .+ μ .* bg)
    end

    return ZeroProblem(res_fn; jacobian = jac_fn, jvp = jvp_fn,
                       parameter_name = parameter_name, metric = metric)
end

# Helper counts for staged unknowns and equations.
@inline n_symmetry_speeds(prob::ZeroProblem) =
    isnothing(prob.symmetry_freezer) ? 0 : length(prob.symmetry_freezer.speed_names)
@inline n_unfolding_params(prob::ZeroProblem) =
    isnothing(prob.unfolding) ? 0 : length(prob.unfolding.names)
@inline n_inactive_monitors(prob::ZeroProblem) =
    count(m -> !m.active, prob.monitors)
@inline n_active_monitors(prob::ZeroProblem) =
    count(m -> m.active, prob.monitors)

"""
    problem_dimension(prob::ZeroProblem, u, p)

Return a named tuple `(; state_dim, aux_dim, unknowns, base_equations,
phase_equations, constraint_equations, equations, active_monitors,
inactive_monitors, expected_dimension)` auditing the staged degree-of-freedom
bookkeeping of [Dankowicz and Schilder (2013)](@cite:Dankowicz2013),
pp. 23–24 and 30–31.

For regular one-parameter continuation, `expected_dimension` must equal `1`.

```jldoctest
julia> using WaveContinuation

julia> prob = ZeroProblem((u, p) -> [u[1]^2 + (u[2] - 1)^2 - 1];
                          monitors = [MonitorFunction(:r2, (u, p) -> u[1]^2 + u[2]^2)]);

julia> problem_dimension(prob, [1.0, 1.0], 0.0).expected_dimension
2
```
"""
function problem_dimension(prob::ZeroProblem, u::AbstractVector, p::Real)
    n_state = length(u)
    n_speed = n_symmetry_speeds(prob)
    n_unfold = n_unfolding_params(prob)
    n_aux = n_speed + n_unfold
    base_state_len = n_state - n_aux
    base_state_len >= 1 ||
        throw(ArgumentError(lazy"State vector length $n_state is too small for $n_aux auxiliary unknown(s) ($n_speed speed(s) and $n_unfold unfolding parameter(s))."))
    base_u = view(u, 1:base_state_len)
    f0 = prob.residual(base_u, p)
    m_base = length(f0)
    m_phase = n_speed
    m_constr = n_inactive_monitors(prob)
    m_total = m_base + m_phase + m_constr
    # Note: unknowns = length(u) + 1 (primary parameter p), where u already packs any auxiliary scalars when running staged.
    n_unk = n_state + 1
    return (
        state_dim = base_state_len,
        aux_dim = n_aux,
        unknowns = n_unk,
        base_equations = m_base,
        phase_equations = m_phase,
        constraint_equations = m_constr,
        equations = m_total,
        active_monitors = n_active_monitors(prob),
        inactive_monitors = m_constr,
        expected_dimension = n_unk - m_total,
    )
end

# ---------------------------------------------------------------------------
# BranchPoint, SpecialPoint, ANMArc, WaveBranch
# ---------------------------------------------------------------------------

"""
    BranchPoint{T, V, M}

Store a single accepted point along a one-parameter continuation branch,
recording the state `u`, parameter `p`, unit oriented tangent
`(tangent_state, tangent_param)`, cumulative arclength `arclength`, monitor
values `monitors`, residual and linear-solve diagnostics, condition estimate,
`WaterWaveBase.PrecisionVerdict`, event classification (`:init`, `:regular`,
`:LP`, `:BP`, `:boundary`, `:terminal`, `:special`, `:turning_monitor`, or
`:anm_arc`), step `index`, and validity flag `valid` (`false` on unrefined
`:terminal` stops).

```jldoctest
julia> using WaveContinuation

julia> prob = ZeroProblem((u, p) -> [u[1]^2 - p]);

julia> br = continue_branch(prob, [0.5], 0.25, PALC(; step = 0.1, max_steps = 3));

julia> br[1] isa BranchPoint && br[1].event === :init
true
```
"""
struct BranchPoint{T<:AbstractFloat, V<:AbstractVector, M<:NamedTuple, PV}
    state::V
    parameter::T
    tangent_state::V
    tangent_param::T
    arclength::T
    monitors::M
    residual_norm::T
    plane_residual::T
    step_size::T
    newton_iters::Int
    linear_residual::T
    condition_estimate::T
    precision_verdict::PV
    event::Symbol
    index::Int
    valid::Bool
end

"""
    SpecialPoint{T, BP}

Store a located singularity, turning monitor, or event along a
[`WaveBranch`](@ref) in the seven fields `kind` (`:LP`, `:BP`, `:boundary`,
`:terminal`, `:special`, `:turning_monitor`), `point` (converged
[`BranchPoint`](@ref)), `bracket` `(index_left, index_right)`, `residual`,
`converged`, human-readable `label`, and `diagnostics` (a named tuple holding
estimated Jacobian ranks, nondegeneracy flags such as `is_quadratic_fold` or
`is_simple_bp`, fold curvature (`d²p/ds²` in arclength from [`locate_fold`](@ref)
and `d²p/da²` in local tangent coordinate from [`ANM`](@ref)), or branch-point
projected Hessian and discriminant).

```jldoctest
julia> using WaveContinuation

julia> prob = ZeroProblem((u, p) -> [u[1]^2 - p]);

julia> br = continue_branch(prob, [0.5], 0.25, PALC(; step = 0.15, max_steps = 12, direction = -1));

julia> !isempty(folds(br)) && first(folds(br)) isa SpecialPoint
true
```
"""
struct SpecialPoint{T<:AbstractFloat, BP<:BranchPoint, D<:NamedTuple}
    kind::Symbol
    point::BP
    bracket::Tuple{Int, Int}
    residual::T
    converged::Bool
    label::Symbol
    diagnostics::D
end

# ANMArc is defined in src/anm.jl; WaveBranch stays parametric in ARC.

"""
    WaveBranch{T, BP, SP, ARC}

Standardized one-parameter solution branch returned by [`continue_branch`](@ref)
and consumed by steady-wave, dispersive-wave, orbit-continuation, bifurcation,
and stability solvers across WaterWaveLab.

Behaves as an indexable sequence of [`BranchPoint`](@ref) records (`length(br)`,
`br[i]`, `for pt in br`) and provides direct accessors [`states`](@ref),
[`parameters`](@ref), [`monitor_values`](@ref), [`special_points`](@ref),
[`folds`](@ref), and [`branch_points`](@ref), together with work counters
`factorizations`, `linear_solves`, and `residual_evals`.

```jldoctest
julia> using WaveContinuation

julia> prob = ZeroProblem((u, p) -> [u[1]^2 - p]);

julia> br = continue_branch(prob, [1.0], 1.0, PALC(; step = 0.2, max_steps = 4));

julia> length(br) == 5 && br.status === :max_steps
true
```
"""
struct WaveBranch{T<:AbstractFloat, BP<:BranchPoint, SP<:SpecialPoint, ARC, MET, MD<:NamedTuple}
    points::Vector{BP}
    specials::Vector{SP}
    arcs::Vector{ARC}
    method::MET
    status::Symbol
    parameter_name::Symbol
    factorizations::Int
    linear_solves::Int
    residual_evals::Int
    metadata::MD
end

function WaveBranch(points::Vector{BP}, specials::Vector{SP}, arcs::Vector{ARC},
                    method::MET, status::Symbol, parameter_name::Symbol,
                    factorizations::Int, linear_solves::Int, residual_evals::Int,
                    metadata::MD) where {T<:AbstractFloat, BP<:BranchPoint{T},
                                         SP<:SpecialPoint, ARC, MET, MD<:NamedTuple}
    return WaveBranch{T, BP, SP, ARC, MET, MD}(
        points, specials, arcs, method, status, parameter_name,
        factorizations, linear_solves, residual_evals, metadata)
end

Base.length(br::WaveBranch) = length(br.points)
Base.isempty(br::WaveBranch) = isempty(br.points)
Base.firstindex(br::WaveBranch) = firstindex(br.points)
Base.lastindex(br::WaveBranch) = lastindex(br.points)
Base.getindex(br::WaveBranch, i) = br.points[i]
Base.iterate(br::WaveBranch, state...) = iterate(br.points, state...)
Base.eltype(::Type{WaveBranch{T, BP, SP, ARC, MET, MD}}) where {T, BP, SP, ARC, MET, MD} = BP

"""
    states(branch::WaveBranch)

Return the vector of solution state vectors along `branch`.

```jldoctest
julia> using WaveContinuation

julia> prob = ZeroProblem((u, p) -> [u[1] - p]);

julia> br = continue_branch(prob, [0.0], 0.0, PALC(; step = 0.5, max_steps = 2));

julia> length(states(br)) == 3
true
```
"""
states(br::WaveBranch) = [pt.state for pt in br.points]

"""
    parameters(branch::WaveBranch)

Return the vector of continuation parameter values along `branch`.

```jldoctest
julia> using WaveContinuation

julia> prob = ZeroProblem((u, p) -> [u[1] - p]);

julia> br = continue_branch(prob, [0.0], 0.0, PALC(; step = 0.5, max_steps = 2));

julia> length(parameters(br)) == 3
true
```
"""
parameters(br::WaveBranch) = [pt.parameter for pt in br.points]

"""
    monitor_values(branch::WaveBranch, name::Symbol)

Return the vector of recorded values of monitor `name` along `branch`.

```jldoctest
julia> using WaveContinuation

julia> prob = ZeroProblem((u, p) -> [u[1] - p]; monitors = [MonitorFunction(:sq, (u, p) -> u[1]^2)]);

julia> br = continue_branch(prob, [0.0], 0.0, PALC(; step = 0.5, max_steps = 2));

julia> length(monitor_values(br, :sq)) == 3
true
```
"""
function monitor_values(br::WaveBranch, name::Symbol)
    isempty(br.points) && return Any[]
    haskey(br.points[1].monitors, name) ||
        throw(ArgumentError(lazy"Monitor :$name is not recorded on this WaveBranch. Available monitors: $(keys(br.points[1].monitors))."))
    return [getproperty(pt.monitors, name) for pt in br.points]
end

"""
    special_points(branch::WaveBranch; kind = nothing)

Return all located [`SpecialPoint`](@ref) entries on `branch`, optionally
filtered by `kind` (`:LP`, `:BP`, `:boundary`, `:terminal`, `:special`, or
`:turning_monitor`).

```jldoctest
julia> using WaveContinuation

julia> prob = ZeroProblem((u, p) -> [u[1]^2 - p]);

julia> br = continue_branch(prob, [0.5], 0.25, PALC(; step = 0.15, max_steps = 12, direction = -1));

julia> length(special_points(br; kind = :LP)) >= 1
true
```
"""
function special_points(br::WaveBranch; kind::Union{Nothing, Symbol} = nothing)
    isnothing(kind) && return copy(br.specials)
    return [sp for sp in br.specials if sp.kind === kind]
end

"""
    folds(branch::WaveBranch)

Return all located simple fold (`:LP`) special points along `branch`.

```jldoctest
julia> using WaveContinuation

julia> prob = ZeroProblem((u, p) -> [u[1]^2 - p]);

julia> br = continue_branch(prob, [0.5], 0.25, PALC(; step = 0.15, max_steps = 12, direction = -1));

julia> abs(folds(br)[1].point.parameter) < 1e-10
true
```
"""
folds(br::WaveBranch) = special_points(br; kind = :LP)

"""
    branch_points(branch::WaveBranch)

Return all located simple branch points (`:BP`) along `branch`.

```jldoctest
julia> using WaveContinuation

julia> prob = ZeroProblem((u, p) -> [u[1] * (u[1] - p)]);

julia> br = continue_branch(prob, [0.0], -0.4, PALC(; step = 0.15, max_steps = 10, detect_branch_points = true));

julia> !isempty(branch_points(br))
true
```
"""
branch_points(br::WaveBranch) = special_points(br; kind = :BP)

# ---------------------------------------------------------------------------
# Compact Base.show methods
# ---------------------------------------------------------------------------

function Base.show(io::IO, m::EuclideanMetric)
    print(io, "EuclideanMetric(state_weight=", m.state_weight, ", param_weight=", m.param_weight, ")")
end

function Base.show(io::IO, m::WeightedMetric)
    print(io, "WeightedMetric(length=", length(m.state_weights), ", param_weight=", m.param_weight, ")")
end

function Base.show(io::IO, m::MonitorFunction)
    print(io, "MonitorFunction(:", m.name, ", ", m.active ? "active" : "inactive(target=$(m.target))")
    m.event !== :none && print(io, ", event=:", m.event, ", levels=", length(m.levels))
    print(io, ")")
end

function Base.show(io::IO, f::SymmetryFreezer)
    print(io, "SymmetryFreezer(", length(f.symmetries), " symmetry action(s), ",
          length(f.speed_names), " speed(s): ", join(string.(f.speed_names), ", "), ")")
end

function Base.show(io::IO, u::HamiltonianUnfolding)
    print(io, "HamiltonianUnfolding(", length(u.names), " parameter(s): ",
          join(string.(u.names), ", "), ")")
end

function Base.show(io::IO, prob::ZeroProblem)
    print(io, "ZeroProblem(parameter=:", prob.parameter_name, ", monitors=", length(prob.monitors))
    !isnothing(prob.symmetry_freezer) && print(io, ", frozen=", length(prob.symmetry_freezer.speed_names))
    !isnothing(prob.unfolding) && print(io, ", unfolding=", length(prob.unfolding.names))
    print(io, ")")
end

function Base.show(io::IO, pt::BranchPoint)
    print(io, "BranchPoint(#", pt.index, ", p=", pt.parameter, ", s=", pt.arclength,
          ", ‖F‖=", pt.residual_norm, ", event=:", pt.event, ")")
end

function Base.show(io::IO, sp::SpecialPoint)
    print(io, "SpecialPoint(:", sp.kind, ", label=:", sp.label, ", p=", sp.point.parameter,
          ", residual=", sp.residual, ", converged=", sp.converged, ")")
end

function Base.show(io::IO, br::WaveBranch)
    print(io, "WaveBranch(", length(br.points), " points, ", length(br.specials), " special(s), ",
          "status=:", br.status, ", factorizations=", br.factorizations, ")")
end

function Base.show(io::IO, ::MIME"text/plain", br::WaveBranch)
    println(io, "WaveBranch (", length(br.points), " points, status = :", br.status, ", method = ", br.method, ")")
    if !isempty(br.points)
        pmin, pmax = extrema(pt.parameter for pt in br.points)
        println(io, "  parameter :", br.parameter_name, " in [", pmin, ", ", pmax, "]")
    end
    println(io, "  work: ", br.factorizations, " factorizations, ",
            br.linear_solves, " linear solves, ", br.residual_evals, " residual evaluations")
    if !isempty(br.arcs)
        println(io, "  ANM arcs: ", length(br.arcs))
    end
    if !isempty(br.specials)
        print(io, "  specials: ", join((string(":", sp.kind, " at p=", sp.point.parameter) for sp in br.specials), "; "))
    else
        print(io, "  specials: none")
    end
end
