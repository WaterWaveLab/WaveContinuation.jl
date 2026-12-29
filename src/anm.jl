# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)

# LinearAlgebra: dot, eigvals, issuccess, logabsdet, lu, norm.
# WaterWaveBase: PrecisionPolicy, accumulator_precision, assess_precision, unit_roundoff.
using LinearAlgebra: dot, eigvals, issuccess, logabsdet, lu, norm
using WaterWaveBase: PrecisionPolicy, accumulator_precision, assess_precision, unit_roundoff

"""
    ANM(; order=20, tol=1e-6, disp_tol=nothing, pade=true, pade_tol=1e-4,
        max_arcs=50, max_arc_step=Inf, min_arc_step=1e-10, direction=1,
        samples_per_arc=8, corrector_polish=true, polish_tol=nothing,
        polish_seed=true, linear_solver=BEMBordered(), detect_folds=true,
        detect_branch_points=false, parameter_bounds=nothing,
        precision_policy=PrecisionPolicy(; mode=:warn))

Follow a regular curve of zeros by the asymptotic numerical method of
[Najah et al. (1998)](@cite:Najah1998). The order must be at least three.
The local coordinate measures displacement along the initial unit tangent.
The direction chooses its orientation at the seed.

The tolerance `tol` bounds the sampled absolute infinity norm of the
residual. An optional `disp_tol` limits the last relative displacement term.
The rational extension compares two successive approximants to `pade_tol`,
following [Elhage-Hussein et al. (2000)](@cite:Elhage-Hussein2000), p. 6989.
The step limits refer to the local coordinate. An arc contributes
`samples_per_arc` interior samples and its endpoint. Polishing uses an
additional bordered solve for each Newton update.

```jldoctest
julia> using WaveContinuation

julia> ANM(; order=25, pade=false).order
25
```
"""
struct ANM{S<:AbstractBorderedSolver,PP<:PrecisionPolicy}
    order::Int
    tol::Real
    disp_tol::Union{Nothing,Real}
    pade::Bool
    pade_tol::Real
    max_arcs::Int
    max_arc_step::Real
    min_arc_step::Real
    direction::Int
    samples_per_arc::Int
    corrector_polish::Bool
    polish_tol::Union{Nothing,Real}
    polish_seed::Bool
    linear_solver::S
    detect_folds::Bool
    detect_branch_points::Bool
    parameter_bounds::Union{Nothing,Tuple{Real,Real}}
    precision_policy::PP
end

function ANM(; order::Integer = 20, tol::Real = 1e-6, disp_tol::Union{Nothing,Real} = nothing,
             pade::Bool = true, pade_tol::Real = 1e-4, max_arcs::Integer = 50,
             max_arc_step::Real = Inf, min_arc_step::Real = 1e-10, direction::Integer = 1,
             samples_per_arc::Integer = 8, corrector_polish::Bool = true,
             polish_tol::Union{Nothing,Real} = nothing, polish_seed::Bool = true,
             linear_solver::AbstractBorderedSolver = BEMBordered(), detect_folds::Bool = true,
             detect_branch_points::Bool = false,
             parameter_bounds::Union{Nothing,Tuple{Real,Real}} = nothing,
             precision_policy::PrecisionPolicy = PrecisionPolicy(; mode = :warn))
    _check_positive_int("order", order; min_val = 3)
    _check_positive_int("max_arcs", max_arcs)
    _check_positive_int("samples_per_arc", samples_per_arc; min_val = 0)
    _check_positive_weight("tol", tol)
    _check_positive_weight("pade_tol", pade_tol)
    isnothing(disp_tol) || _check_positive_weight("disp_tol", disp_tol)
    isnothing(polish_tol) || _check_positive_weight("polish_tol", polish_tol)
    _check_positive_weight("min_arc_step", min_arc_step)
    max_arc_step isa Bool && throw(ArgumentError("Give a positive maximum step."))
    max_arc_step >= min_arc_step || throw(ArgumentError("Require max_arc_step ⩾ min_arc_step."))
    !(direction isa Bool) && abs(direction) == 1 || throw(ArgumentError("Use direction +1 or -1."))
    if !isnothing(parameter_bounds)
        lo, hi = parameter_bounds
        _check_real_scalar("lower bound", lo)
        _check_real_scalar("upper bound", hi)
        lo < hi || throw(ArgumentError("Give strictly increasing parameter bounds."))
    end
    return ANM(Int(order), tol, disp_tol, pade, pade_tol, Int(max_arcs), max_arc_step,
               min_arc_step, Int(direction), Int(samples_per_arc), corrector_polish,
               polish_tol, polish_seed, linear_solver, detect_folds, detect_branch_points,
               parameter_bounds, precision_policy)
end

Base.show(io::IO, m::ANM) = print(io, "ANM(order=", m.order, ", tol=", m.tol,
                                  ", pade=", m.pade, ", max_arcs=", m.max_arcs, ")")

"""
    ANMArc

Store one local Taylor series and its optional simultaneous rational fit of
[Elhage-Hussein et al. (2000)](@cite:Elhage-Hussein2000), equations (5)–(7).
The zeroth state and parameter occupy index one. The proposed length
`a_max` precedes residual checks and event clipping. The accepted interval
is `0 ⩽ a ⩽ a_end`. A polished endpoint belongs to the branch points.
The interpolant and its sampled residuals describe the uncorrected arc.
For a rational arc, `first_real_pole` bounds the step using both fits.
It can be the left edge of an unresolved interval, even when none of
the numerical roots in `pade_poles` appears real.

```jldoctest
julia> using WaveContinuation

julia> prob = ZeroProblem((u,p) -> [u[1]^2+p-1]);

julia> arc = compute_anm_arc(prob, [0.0], 1.0, [1.0], 0.0, ANM(; pade=false));

julia> arc isa ANMArc && arc.order == 20
true
```
"""
struct ANMArc{T<:AbstractFloat,V<:AbstractVector{T}}
    u_coeffs::Vector{V}
    p_coeffs::Vector{T}
    a_max::T
    a_end::T
    order::Int
    representation::Symbol
    use_pade::Bool
    pade_d::Vector{T}
    pade_d_prev::Vector{T}
    pade_order::Int
    pade_poles::Vector{Complex{T}}
    nearest_pole::T
    first_real_pole::T
    h_poly_defect::T
    h_poly_disp::T
    omitted_residual_norm::T
    sampled_residuals::Vector{T}
    endpoint_residual::T
    polished::Bool
end
Base.show(io::IO, a::ANMArc) = print(io, "ANMArc(", a.representation, ", order=", a.order,
    ", a_end=", a.a_end, ", residual=", a.endpoint_residual, ")")

# Synthetic division in descending powers by x² - s x + p. Differentiate
# both remainder entries during the same pass, including the constant term.
function _anm_quadratic(c, s, p)
    q, ds, dp = copy(c), zero(c), zero(c)
    n = length(c)
    q[2] += s*q[1]
    ds[2] = q[1]
    for i in 3:n
        q[i] -= p*q[i-2]
        dp[i] -= q[i-2] + p*dp[i-2]
        ds[i] -= p*ds[i-2]
        if i < n
            q[i] += s*q[i-1]
            ds[i] += q[i-1] + s*ds[i-1]
            dp[i] += s*dp[i-1]
        end
    end
    return q, ds, dp
end

# Bairstow iteration from Appendix B of Elhage-Hussein et al. (2000).
# Work in the original precision, with independent starts if a pair stalls.
function _anm_bairstow(c::Vector{T}) where {T}
    roots = Complex{T}[]
    while length(c) > 3
        found = false
        for (s0, p0) in ((0,1), (1,0), (-1,0), (0,-1), (1,1), (-1,1), (0,0), (2,-2))
            s, p = T(s0), T(p0)
            for _ in 1:128
                q, ds, dp = _anm_quadratic(c, s, p)
                f, g = q[end-1], q[end]
                if max(abs(f), abs(g)) <= 16 * eps(T) * norm(c, Inf)
                    _anm_pair!(roots, s, p)
                    c = q[1:end-2]
                    found = true
                    break
                end
                det = ds[end-1]*dp[end] - ds[end]*dp[end-1]
                (iszero(det) || !isfinite(det)) && break
                s -= (f*dp[end] - g*dp[end-1])/det
                p -= (g*ds[end-1] - f*ds[end])/det
                isfinite(s) && isfinite(p) || break
            end
            found && break
        end
        found || throw(ArgumentError("The quadratic root iteration failed to converge."))
    end
    if length(c) == 3
        _anm_pair!(roots, -c[2]/c[1], c[3]/c[1])
    else
        push!(roots, -c[2]/c[1])
    end
    return roots
end

function _anm_pair!(roots, s, p)
    Δ = s^2 - 4p
    if Δ < 0
        z = complex(s, sqrt(-Δ))/2
        push!(roots, z, conj(z))
    else
        q = (s + copysign(sqrt(Δ), s))/2
        push!(roots, q, iszero(q) ? q : p/q)
    end
end

# Evaluate the normalized backward error without large powers of the root.
function _anm_polyerror(c, r)
    forward = abs(r) <= 1
    z = forward ? r : inv(r)
    v, b = zero(z), zero(abs(z))
    for j in (forward ? (length(c):-1:1) : (1:length(c)))
        v = v*z + c[j]
        b = b*abs(z) + abs(c[j])
    end
    return iszero(b) ? abs(v) : abs(v)/b
end

"""
    pade_roots(d)

Estimate the complex roots of a nonzero real denominator given in
ascending coefficient order. Ignore zero high coefficients and check
each root against the original polynomial. In the scaled reciprocal
variable, degrees above two use companion eigenvalues for `Float32` and
`Float64`, and Bairstow iteration in extended precision following
[Elhage-Hussein et al. (2000)](@cite:Elhage-Hussein2000), Appendix B.
Linear and quadratic factors are solved directly. An unresolved factor
or excessive root residual raises an `ArgumentError`. A multiple real
root can split into complex estimates. Before accepting a rational arc,
[`compute_anm_arc`](@ref) also checks both denominators in the Bernstein
basis on the full interval from zero to `a_end`.

```jldoctest
julia> using WaveContinuation

julia> pade_roots([1.0, -2.0, 0.0]) == [0.5]
true
```
"""
function pade_roots(d::AbstractVector{<:Real})
    T = float(eltype(d))
    all(isfinite, d) || throw(ArgumentError("Give finite polynomial coefficients."))
    i, j = findfirst(!iszero, d), findlast(!iszero, d)
    isnothing(i) && throw(ArgumentError("The zero polynomial has no isolated roots."))
    roots = zeros(Complex{T}, i-1)
    n = j - i
    iszero(n) && return roots
    a = T.(d[i:j])
    # The monic reciprocal has all coefficients bounded by one. This
    # avoids a huge companion entry for a nearly vanishing highest term.
    l0 = log(abs(a[1]))
    shift = minimum((l0 - log(abs(a[k+1])))/T(k) for k in 1:n if !iszero(a[k+1]))
    scale = exp(shift)
    c = ones(T, n+1)
    for k in 1:n
        v = a[k+1]
        c[k+1] = iszero(v) ? zero(T) :
            sign(v)*sign(a[1])*exp(log(abs(v))-l0 + k*shift)
    end
    z = if n <= 2 || !(T <: Union{Float32, Float64})
        _anm_bairstow(c)
    else
        C = zeros(T, n, n)
        C[1,:] .= .-c[2:end]
        for k in 2:n
            C[k,k-1] = one(T)
        end
        Complex{T}.(eigvals(C))
    end
    for w in z
        r = scale / w
        isfinite(r) && _anm_polyerror(a, r) <= 256 * n * eps(T) ||
            throw(ArgumentError("A denominator root failed the backward error check."))
        push!(roots, r)
    end
    return roots
end

function _anm_denominator(α::Matrix{T}, m) where {T}
    d = ones(T, m)
    for r in 1:m-1
        j = m-r
        v = α[m,j]
        for k in 1:r-1
            v += d[k+1]*α[m-k,j]
        end
        d[r+1] = -v/α[j,j]
    end
    return d
end

function _anm_empty_fit(::Type{T}) where {T}
    return (d = T[1], d_prev = T[1], order = 0, poles = Complex{T}[],
            nearest_pole = T(Inf), first_real_pole = T(Inf), valid = false)
end

function _anm_forward_root(roots::Vector{Complex{T}}) where {T}
    h = T(Inf)
    for r in roots
        if real(r) > 0 && abs(imag(r)) <= 8sqrt(eps(T))*max(one(T),abs(r))
            h = min(h, real(r))
        end
    end
    return h
end

# A control carries its value and an absolute uncertainty. Propagate the
# incoming radii with the absolute weights. Allow for the weight division,
# two products and the sums in each update, including rounding of the
# radius itself. The floor covers gradual underflow. Cancellation must
# never reduce the allowance along with the computed value.
function _anm_control(x::T, y::T, c::T, radius::T) where {T}
    scale = abs(x) + abs(y) + abs(c) + radius
    return (x + y + c, radius + 32eps(T)*scale + floatmin(T))
end

# Horner in the Bernstein basis at a = lo(1-t) + hi*t. Multiplying a
# degree k-1 basis function by 1-t or t gives the adjacent binomial
# ratios (k-j)/k and j/k. Adding a constant shifts every control by it.
# See Hansford, Bézier Techniques (2002), pp. 77, 80–82, (4.6), (4.8)–(4.9).
function _anm_bernstein(c, m, lo::T, hi::T) where {T}
    b = Vector{Tuple{T,T}}(undef,m+1)
    # Reserve the relative margin used by the Horner denominator check
    # in _anm_at, in addition to the conversion and subdivision errors.
    margin = (128 + 8m)*eps(T)
    leading = T(c[m+1])
    b[1] = (leading, margin*abs(leading) + floatmin(T))
    for k in 1:m
        v = T(c[m-k+1])
        for j in k:-1:0
            x, rx = j == k ? (zero(T),zero(T)) : b[j+1]
            y, ry = j == 0 ? (zero(T),zero(T)) : b[j]
            s, t = T(k-j)/k, T(j)/k
            r = margin*abs(v) + s*(abs(lo)*rx) + t*(abs(hi)*ry)
            b[j+1] = _anm_control(s*(lo*x),t*(hi*y),v,r)
        end
    end
    return b
end

function _anm_unresolved!(b, lo::T, hi::T, depth) where {T}
    # Nonnegative basis functions sum to one. A strict common sign
    # survives everywhere, including both endpoints of the interval.
    all(z -> isfinite(z[1]) && isfinite(z[2]), b) || return (lo,hi)
    (all(z -> z[1] > z[2], b) || all(z -> z[1] < -z[2], b)) && return nothing
    mid = signbit(lo) == signbit(hi) ? lo + (hi-lo)/2 : lo/2 + hi/2
    (iszero(depth) || !(lo < mid < hi)) && return (lo,hi)

    # De Casteljau bisection leaves the left polygon in b. Save the
    # opposite edge of the same triangle for the right polygon.
    right = similar(b)
    right[end] = b[end]
    for k in 1:length(b)-1
        for j in length(b):-1:k+1
            x, rx = b[j-1]
            y, ry = b[j]
            b[j] = _anm_control(x/2,y/2,zero(T),rx/2 + ry/2)
        end
        right[end-k] = b[end]
    end
    left = _anm_unresolved!(b,lo,mid,depth-1)
    return isnothing(left) ? _anm_unresolved!(right,mid,hi,depth-1) : left
end

# Return nothing only if the whole closed interval is clear. Otherwise
# return the first unresolved subinterval, including possible even roots.
function _exclude_polynomial_zeros(coeffs, a_lo, a_hi; max_depth=24)
    depth = _check_positive_int("max_depth",max_depth; min_val=0)
    T = float(promote_type(eltype(coeffs),typeof(a_lo),typeof(a_hi)))
    lo, hi = T(a_lo), T(a_hi)
    isfinite(lo) && isfinite(hi) && lo <= hi ||
        throw(ArgumentError("Give a finite ordered interval."))
    n = findlast(!iszero,coeffs)
    isnothing(n) && return (lo,hi)
    b = _anm_bernstein(coeffs,n-1,lo,hi)
    return _anm_unresolved!(b,lo,hi,depth)
end

"""
    vector_pade(u_coeffs, p_coeffs; metric=EuclideanMetric(), include_param=true)

Fit a single denominator to all coordinates by twice orthogonalizing the
nonconstant coefficient vectors in increasing degree. The projection can
use displacement alone by setting `include_param=false`. Both fits still
reconstruct the parameter with the same coefficients as the state.

For `m` input orders, the returned `d` has degree at most `m−1` and
`d_prev` is fitted independently using `m−1` columns. A dependent last
column is usable because its norm is never a divisor. Earlier rank loss
reduces the order. Inspect `valid` before using the fit. The construction
follows [Najah et al. (1998)](@cite:Najah1998), Appendix 1, and
[Elhage-Hussein et al. (2000)](@cite:Elhage-Hussein2000), Appendix A.

The fields `poles`, `nearest_pole` and `first_real_pole` describe numerical
root estimates for `d`. Above degree two, [`pade_roots`](@ref) uses companion
eigenvalues for `Float32` and `Float64` and Bairstow iteration in extended
precision. Given a proposed step, [`compute_anm_arc`](@ref) also excludes
zeros of both `d` and `d_prev` on `[0, a_end]` by Bernstein subdivision.

```jldoctest
julia> using WaveContinuation

julia> fit = vector_pade([[0.0], [1.0], [0.0], [0.0]], [0.0, 0.0, 1.0, 2.0]);

julia> fit.d == [1, -2, 0]
true
```
"""
function vector_pade(u_coeffs, p_coeffs; metric = EuclideanMetric(), include_param::Bool = true)
    length(u_coeffs) == length(p_coeffs) && !isempty(p_coeffs) ||
        throw(DimensionMismatch("Supply matching state and parameter series, including degree zero."))
    n = length(first(u_coeffs))
    all(u -> length(u) == n, u_coeffs) || throw(DimensionMismatch("State lengths differ."))
    T = float(promote_type(eltype(first(u_coeffs)), eltype(p_coeffs)))
    P = length(p_coeffs)-1
    P >= 3 || return _anm_empty_fit(T)
    α = zeros(T, P, P)
    basis = Vector{Vector{T}}()
    params = T[]
    m = P
    for i in 1:P
        x = collect(T, u_coeffs[i+1])
        p = include_param ? T(p_coeffs[i+1]) : zero(T)
        scale = metric_norm(metric, x, p)
        for _ in 1:2, j in 1:i-1
            a = T(metric_dot(metric, basis[j], params[j], x, p))
            α[i,j] += a
            x .-= a .* basis[j]
            p -= a*params[j]
        end
        α[i,i] = T(metric_norm(metric, x, p))
        if !isfinite(α[i,i]) || α[i,i] <= sqrt(eps(T))*scale
            m = i
            break
        end
        push!(basis, x ./ α[i,i])
        push!(params, p/α[i,i])
    end
    while m >= 3
        d = _anm_denominator(α, m)
        prev = _anm_denominator(α, m-1)
        while length(prev) > 1 && iszero(last(prev))
            pop!(prev)
        end
        if all(isfinite, d) && all(isfinite, prev) && any(!iszero, @view d[2:end])
            try
                poles = pade_roots(d)
                nearest = minimum(abs, poles; init = T(Inf))
                return (; d, d_prev = prev, order = m, poles, nearest_pole = nearest,
                        first_real_pole = _anm_forward_root(poles), valid = true)
            catch err
                err isa ArgumentError || rethrow()
            end
        end
        m -= 1
    end
    return _anm_empty_fit(T)
end

# Store the numerator of the increment only. The degree of the previous
# numerator is m-2 even when its denominator has trailing zeros.
function _anm_curve(u, p::Vector{T}, d = T[1], m = 0) where {T}
    if iszero(m)
        return (; u0 = first(u), p0 = first(p), u = u[2:end], p = p[2:end], d)
    end
    U, P = copy.(u[2:m]), p[2:m]
    for k in 1:m-1, r in 1:min(k-1, length(d)-1)
        U[k] .+= d[r+1] .* u[k-r+1]
        P[k] += d[r+1]*p[k-r+1]
    end
    return (; u0 = first(u), p0 = first(p), u = U, p = P, d)
end
_anm_curve(a::ANMArc) = a.use_pade ?
    _anm_curve(a.u_coeffs, a.p_coeffs, a.pade_d, a.pade_order) :
    _anm_curve(a.u_coeffs, a.p_coeffs)

function _anm_at(curve, a::T) where {T}
    D, dD, sizeD = zero(T), zero(T), zero(T)
    for c in Iterators.reverse(curve.d)
        dD = a*dD + D
        D = a*D + c
        sizeD = abs(a)*sizeD + abs(c)
    end
    isfinite(D) && abs(D) > 64eps(T)*sizeD ||
        throw(DomainError(a, "The rational arc is too close to a pole."))
    u, du = zero(curve.u0), zero(curve.u0)
    p, dp = zero(T), zero(T)
    for k in reverse(eachindex(curve.p))
        u .+= curve.u[k]
        p += curve.p[k]
        du .= a .* du .+ u
        dp = a*dp + p
        u .*= a
        p *= a
    end
    u ./= D
    p /= D
    du .= (du .- dD .* u) ./ D
    dp = (dp-dD*p)/D
    u .+= curve.u0
    p += curve.p0
    return (; u, p, du, dp)
end

"""
    evaluate_arc(arc, a)

Return the interpolated state and parameter as `(; u, p)` at local
coordinate `a`. Only the interval through `arc.a_end` has been sampled.
The shared denominator follows [Najah et al. (1998)](@cite:Najah1998),
equations (6)–(8). Evaluation too close to a pole raises a `DomainError`.

```jldoctest
julia> using WaveContinuation

julia> prob = ZeroProblem((u,p) -> [u[1]^2+p-1]);

julia> arc = compute_anm_arc(prob, [0.0], 1.0, [1.0], 0.0, ANM(; pade=false));

julia> evaluate_arc(arc, 0.5)
(u = [0.5], p = 0.75)
```
"""
function evaluate_arc(arc::ANMArc{T}, a::Real) where {T}
    z = _anm_at(_anm_curve(arc), T(a))
    return (u = z.u, p = z.p)
end

"""
    evaluate_arc_derivative(arc, a)

Return `(; du, dp)` with respect to the local coordinate. The derivative
includes the denominator derivative in the rational representation of
[Elhage-Hussein et al. (2000)](@cite:Elhage-Hussein2000), equation (6).
Normalize it in the continuation metric before using it as a unit tangent.

```jldoctest
julia> using WaveContinuation

julia> prob = ZeroProblem((u,p) -> [u[1]^2+p-1]);

julia> arc = compute_anm_arc(prob, [0.0], 1.0, [1.0], 0.0, ANM(; pade=false));

julia> evaluate_arc_derivative(arc, 0.5)
(du = [1.0], dp = -1.0)
```
"""
function evaluate_arc_derivative(arc::ANMArc{T}, a::Real) where {T}
    z = _anm_at(_anm_curve(arc), T(a))
    return (du = z.du, dp = z.dp)
end

function _anm_pade_length(curve, prev, metric, h::T, cap::T, tol::T) where {T}
    cap > h || return zero(T)
    function acceptable(x)
        try
            v = _anm_at(curve, x).u
            w = _anm_at(prev, x).u
            δ = metric_norm(metric, v .- curve.u0)
            return isfinite(δ) && δ > 0 && metric_norm(metric, v .- w) <= tol*δ
        catch err
            err isa DomainError || rethrow()
            return false
        end
    end
    all(i -> acceptable(h*(T(i)/4)), 1:4) || return zero(T)
    # Find the first failed comparison before bisecting. A later agreement
    # need not mean the interval in between is usable.
    lo = h
    while lo < cap
        hi = min(cap, lo + lo/4)
        hi > lo || return lo
        if !acceptable(hi)
            while hi-lo > 8eps(T)*hi
                mid = lo + (hi-lo)/2
                lo < mid < hi || break
                if acceptable(mid)
                    lo = mid
                else
                    hi = mid
                end
            end
            return lo
        end
        lo = hi
    end
    return lo
end

# Residual counts include evaluations on jets and the base call in
# problem_dimension. User-supplied derivative callbacks are opaque.
function _anm_problem(prob, work)
    function residual(u, p)
        work.residual_evals += 1
        return prob.residual(u, p)
    end
    taylor = if !isnothing(prob.taylor)
        (u,p) -> begin
            work.residual_evals += 1
            prob.taylor(u, p)
        end
    end
    # Avoid differentiating by subtraction when the model already admits
    # series arithmetic. The first-order seed includes the parameter.
    jvp = if !isnothing(prob.jacobian) || !isnothing(prob.jvp)
        prob.jvp
    elseif !isnothing(taylor)
        (u,p,v,q) -> last(taylor((collect(u),collect(v)), (p,q)))
    else
        (u,p,v,q) -> begin
            r = residual(ContinuationJet.(u,v,1), ContinuationJet(p,q,1))
            [jet_coeff(y,1) for y in r]
        end
    end
    return ZeroProblem(residual; jacobian = prob.jacobian, jvp, taylor,
        adjoint_jvp = prob.adjoint_jvp, metric = prob.metric, monitors = prob.monitors,
        symmetry_freezer = prob.symmetry_freezer, unfolding = prob.unfolding,
        parameter_name = prob.parameter_name, problem_factory = prob.problem_factory)
end

function _anm_unit(metric, u::Vector{T}, p::T) where {T}
    scale = metric_norm(metric, u, p)
    isfinite(scale) && scale > 0 || throw(ArgumentError("Give a finite nonzero tangent."))
    return T.(u ./ scale), T(p/scale)
end

function _anm_factor(A, b, q, r, metric, method, work)
    c, d = metric_covector(metric, q, r)
    method.linear_solver isa KrylovBordered || (work.factorizations += 1)
    return factorize_bordered(A, b, c, d; solver = method.linear_solver)
end

function _anm_solve(F, f, g, work)
    work.linear_solves += 1
    sol = bordered_solve(F, f, g)
    # A direct fallback during the solve is separate from a cache that
    # already holds a direct factorization at an exact fold.
    if sol.used_fallback && !F.used_fallback
        work.factorizations += 1
        work.linear_solves += 1
    end
    return sol
end

struct _ANMFailure <: Exception
    status::Symbol
end
Base.showerror(io::IO, e::_ANMFailure) = print(io, "The ANM arc failed (", e.status, ").")

function _anm_coefficients(prob, u::Vector{T}, p::T, q, r, metric, method, work;
                           auto_reference = false) where {T}
    A, b = evaluate_jacobian(prob, u, p)
    # An exactly absent column identifies the tangent at a regular zero.
    # At a coordinate fold choose that axis before factoring the border.
    k0 = iszero(b) ? length(u)+1 : findfirst(j -> iszero(view(A,:,j)), axes(A,2))
    if auto_reference && !isnothing(k0) && k0 <= length(u)
        q = zeros(T,length(u))
        q[k0] = T(method.direction)
        q, r = _anm_unit(metric, q, zero(T))
    end
    F = _anm_factor(A, b, q, r, metric, method, work)
    w = _anm_solve(F, zeros(T,length(u)), one(T), work)
    if !w.converged && auto_reference && isnothing(k0)
        # A general fold may require a new reference. Reuse the Jacobian
        # and account for both the null-space search and the second border.
        S = _generic_svd(hcat(A,b))
        work.factorizations += 1
        v = S.Vt[end,:]
        v .*= T(method.direction)*sign(v[argmax(abs.(v))])
        q, r = _anm_unit(metric, v[1:end-1], v[end])
        F = _anm_factor(A, b, q, r, metric, method, work)
        w = _anm_solve(F, zeros(T,length(u)), one(T), work)
    end
    w.converged || throw(_ANMFailure(:tangent_failed))
    t, s = _anm_unit(metric, w.x, w.y)
    # Suppress spurious components introduced by the singular-core SVD.
    if !isnothing(k0)
        axis = zeros(T,length(u)+1)
        axis[k0] = sign(F.matrix[end,k0])
        t, s = _anm_unit(metric, axis[1:end-1], axis[end])
    end
    metric_dot(metric, q, r, t, s) > 0 || throw(_ANMFailure(:tangent_failed))
    U, P = [copy(u), t], T[p,s]
    err = T(w.backward_error)
    for k in 2:method.order
        h = evaluate_taylor_jet(prob, U, P, k)
        all(isfinite, h) || throw(_ANMFailure(:nonfinite_series))
        v = _anm_solve(F, -h, zero(T), work)
        v.converged || throw(_ANMFailure(:linear_solve_failed))
        err = max(err, T(v.backward_error))
        # Projection changes the gauge without changing the Jacobian action.
        α = metric_dot(metric, t, s, v.x, v.y)
        push!(U, T.(v.x .- α .* t))
        push!(P, T(v.y - α*s))
    end
    defect = norm(evaluate_taylor_jet(prob, U, P, method.order+1), Inf)
    isfinite(defect) || throw(_ANMFailure(:nonfinite_series))
    # Applying the inverse to the last coordinate already gives a lower
    # bound for the infinity condition number of the bordered matrix.
    κ = max(one(T), T(F.norm_forward * max(norm(w.x, Inf), abs(w.y))))
    return U, P, T(defect), err, κ
end

function _anm_lengths(U, defect::T, metric, method) where {T}
    P = method.order
    A = accumulator_precision(T)
    tol = A(method.tol)
    hr = iszero(defect) ? T(Inf) : T(exp((log(tol)-log(A(defect)))/(P+1)))
    hd = T(Inf)
    if !isnothing(method.disp_tol)
        n1, nP = metric_norm(metric,U[2]), metric_norm(metric,U[end])
        if n1 > 0 && nP > 0
            hd = T(exp((log(A(method.disp_tol))+log(A(n1))-log(A(nP)))/(P-1)))
        end
    end
    h = min(hr, hd, T(method.max_arc_step))
    # Odd/even symmetry and exact polynomials can annihilate a leading
    # defect. Keep a finite trial coordinate even without a user cap.
    isfinite(h) || (h = one(T))
    return hr, hd, h
end

# Include every output sample as well as the four mandatory checks.
function _anm_nodes(::Type{T}, m) where {T}
    return sort!(unique!(vcat([T(j)/m for j in 1:m], T[1,2,3,4] ./ 4)))
end

function _anm_check(prob, curve, h::T, method) where {T}
    vals = T[]
    for f in _anm_nodes(T,method.samples_per_arc+1)
        try
            z = _anm_at(curve, f*h)
            all(isfinite,z.u) && isfinite(z.p) && all(isfinite,z.du) && isfinite(z.dp) ||
                return nothing
            e = T(norm(evaluate_residual(prob, z.u, z.p), Inf))
            isfinite(e) && e <= T(method.tol) || return nothing
            push!(vals,e)
        catch err
            err isa DomainError || rethrow()
            return nothing
        end
    end
    return vals
end

function _anm_unresolved_pole(fit, h::T) where {T}
    limit = T(Inf)
    for d in (fit.d, fit.d_prev)
        interval = _exclude_polynomial_zeros(d,zero(T),h)
        isnothing(interval) || (limit = min(limit,first(interval)))
    end
    return limit
end

function _anm_build(prob, U, P, defect::T, method, metric) where {T}
    hr, hd, h = _anm_lengths(U, defect, metric, method)
    h > 0 || throw(_ANMFailure(:min_arc_step))
    fit = method.pade ? vector_pade(U,P; metric) : _anm_empty_fit(T)
    poly = _anm_curve(U,P)
    trial, curve = h, poly
    pole = fit.first_real_pole
    if fit.valid
        previous_root = try
            _anm_forward_root(pade_roots(fit.d_prev))
        catch ex
            ex isa ArgumentError || rethrow()
            zero(T)
        end
        pole = min(pole,previous_root)
        cap = min(T(method.max_arc_step), T(19)/20*pole)
        isfinite(cap) || (cap = min(4h,floatmax(T)))
        if cap > h
            # Both approximants enter the comparison. A multiple pole
            # may be invisible to the real-root filter on either fit.
            limit = _anm_unresolved_pole(fit,cap)
            if isfinite(limit)
                pole = min(pole,limit)
                bound = T(19)/20*pole
                cap = bound*(one(T)-8eps(T))
                cap < bound || (cap = zero(T))
            end
        end
        if cap > h
            rational = _anm_curve(U,P,fit.d,fit.order)
            prev = _anm_curve(U,P,fit.d_prev,fit.order-1)
            hp = _anm_pade_length(rational,prev,metric,h,cap,T(method.pade_tol))
            if hp > h
                trial, curve = hp, rational
            end
        end
    end
    a = trial
    while a >= T(method.min_arc_step) && a > 0
        use = a > h
        if use
            # Recheck the chosen interval after clipping, comparison
            # and any residual backtracking. Fall back on uncertainty.
            limit = _anm_unresolved_pole(fit,a)
            if isfinite(limit)
                pole = min(pole,limit)
                a = h
                continue
            end
        end
        use || (curve = poly)
        vals = _anm_check(prob,curve,a,method)
        if !isnothing(vals)
            arc = ANMArc(U,P,trial,a,method.order,use ? :pade : :taylor,use,
                         fit.d,fit.d_prev,fit.order,fit.poles,fit.nearest_pole,
                         pole,hr,hd,defect,vals,last(vals),false)
            return arc
        end
        # The first omitted term scales like a^(P+1). Even a modest
        # reduction gives a large safety margin at typical ANM orders.
        # Further rejections halve the step without changing the border.
        shorter = use ? max(h,a/2) : a == h ? (T(4)/5)*a : a/2
        shorter < a || break
        a = shorter
    end
    throw(_ANMFailure(:min_arc_step))
end

"""
    compute_anm_arc(prob, u0, p0, q_u, q_p, method::ANM; metric=prob.metric)

Construct a local interpolant at a supplied solution. Give a transverse
reference direction `(q_u,q_p)`, using a state component at a speed fold.
One bordered factorization supplies the tangent and all coefficients.
Projection onto the tangent complement enforces the normalization of
[Vannucci et al. (1998)](@cite:Vannucci1998), equations (9)–(13).
A final jet evaluation estimates the omitted residual without a solve.
The rational step is limited by numerical pole estimates and Bernstein
zero exclusion for both successive denominators. An unresolved interval
shortens the step or selects the Taylor series. The residual tolerance
applies at the sampled coordinates, including the endpoint. A failed
check can shorten the arc without recomputing coefficients.
The enclosing branch driver handles polishing and events.

```jldoctest
julia> using WaveContinuation

julia> prob = ZeroProblem((u,p) -> [exp(u[1])-1-u[1]+p]);

julia> arc = compute_anm_arc(prob, [0.0], 0.0, [1.0], 1.0, ANM(; order=5));

julia> arc.p_coeffs[3] ≈ -0.5
true
```
"""
function compute_anm_arc(prob::ZeroProblem, u0::AbstractVector, p0::Real, q_u, q_p,
                         method::ANM; metric = prob.metric)
    T = float(promote_type(eltype(u0),typeof(p0)))
    work = WorkCounters()
    u, p = collect(T,u0), T(p0)
    q, r = _anm_unit(metric,collect(T,q_u),T(q_p))
    model = _anm_problem(prob,work)
    U, P, defect, _, _ = _anm_coefficients(model,u,p,q,r,metric,method,work)
    return _anm_build(model,U,P,defect,method,metric)
end

function _anm_bisect(f, a::T, b::T) where {T}
    fa, fb = f(a), f(b)
    iszero(fa) && return a
    iszero(fb) && return b
    isfinite(fa) && isfinite(fb) && signbit(fa) != signbit(fb) ||
        throw(ArgumentError("The event needs a finite sign-changing bracket."))
    while true
        mid = a + (b-a)/2
        if !(a < mid < b) || b-a <= 4eps(T)*max(abs(a),abs(b))
            return abs(fa) < abs(fb) ? a : b
        end
        y = f(mid)
        isfinite(y) || throw(DomainError(mid, "The event function must remain finite."))
        iszero(y) && return mid
        if signbit(fa) == signbit(y)
            a, fa = mid, y
        else
            b, fb = mid, y
        end
    end
end

# Critical points split the interval into monotone pieces. This also
# finds multiple turns inside a single output sampling interval.
function _anm_realzeros(c::Vector{T}, h::T) where {T}
    n = findlast(!iszero, c)
    (isnothing(n) || n == 1) && return T[]
    if n == 2
        x = -c[1]/c[2]
        return 0 <= x <= h ? T[x] : T[]
    end
    dc = T[i*c[i+1] for i in 1:n-1]
    cuts = _anm_realzeros(dc,h)
    push!(cuts,h)
    roots = T[]
    f(x) = evalpoly(x,c)
    a, fa = zero(T), first(c)
    iszero(fa) && push!(roots,a)
    for b in cuts
        fb = f(b)
        if !iszero(fa) && !iszero(fb) && signbit(fa) != signbit(fb)
            push!(roots,_anm_bisect(f,a,b))
        end
        iszero(fb) && push!(roots,b)
        a, fa = b, fb
    end
    return unique!(roots)
end

function _anm_turns(curve,h::T) where {T}
    # Numerator of (N/D)′ with N(0)=0.
    c = zeros(T,length(curve.p)+length(curve.d)-1)
    for i in eachindex(curve.p), j in eachindex(curve.d)
        c[i+j-1] += (i-j+1)*curve.p[i]*curve.d[j]
    end
    roots = _anm_realzeros(c,h)
    dc = T[i*c[i+1] for i in 1:length(c)-1]
    return [(a,evalpoly(a,dc)/evalpoly(a,curve.d)^2) for a in roots
            if a > 0 && !iszero(evalpoly(a,dc))]
end

# An outer degree-one jet differentiates in the state direction V. Its
# inner coefficients are series in a. Thus [a^k] of the outer derivative
# includes A₁V₀ at k=1, including both terms of a quadratic derivative.
function _anm_directional(arc::ANMArc{T}, prob, V, k) where {T}
    U = [ContinuationJet(ContinuationJet{T}(T[arc.u_coeffs[j][i] for j in 1:k+1]),
                         ContinuationJet{T}(T[j <= k ? V[j][i] : zero(T) for j in 1:k+1]),1)
         for i in eachindex(first(arc.u_coeffs))]
    q = ContinuationJet(ContinuationJet{T}(arc.p_coeffs[1:k+1]),1)
    r = evaluate_residual(prob,U,q)
    return T[jet_coeff(jet_coeff(x,1),k) for x in r]
end

"""
    anm_bifurcation_indicator(prob, arc, f_probe; order=min(arc.order,10),
                              probe_norm=f_probe)

Expand a normalized static response near a regular base. The load probe
`f_probe` and the normalization row `probe_norm` must couple to the left
and right null modes, respectively. With `f = f_probe` and `g = probe_norm`,
the normalization is `gᵀV(a) = gᵀV₀ ≠ 0`, where `A₀V₀ = f`. The default
uses `g = f`. One additional factorization of `A₀` serves all orders.
Return `(; mu_coeffs, V_coeffs, zeros_in_arc)`. A zero is a candidate for
rank loss of the state Jacobian. The full augmented Jacobian distinguishes
a simple branch point from a fold.

Coefficient matching in [Vannucci et al. (1998)](@cite:Vannucci1998),
equations (26)–(31), gives `A₀Vₖ = μₖ f − ∑ⱼ₌₁ᵏ AⱼVₖ₋ⱼ`. The sum starts
at first order. Nested jets differentiate the actual residual, retaining
both contributions to the derivative of a quadratic. This diagnostic
requires a jet-compatible residual and uses the Taylor coordinate even
when the arc has a rational extension.

```jldoctest
julia> using WaveContinuation

julia> prob = ZeroProblem((u,p) -> [u[1]^2-p]);

julia> arc = compute_anm_arc(prob, [1.0], 1.0, [0.0], 1.0, ANM(; order=6));

julia> ind = anm_bifurcation_indicator(prob, arc, [1.0]);

julia> ind.mu_coeffs[2] ≈ arc.u_coeffs[2][1]
true
```
"""
function anm_bifurcation_indicator(prob::ZeroProblem, arc::ANMArc{T}, f_probe;
                                    order = min(arc.order,10), probe_norm = f_probe) where {T}
    _check_positive_int("order",order)
    order <= arc.order || throw(ArgumentError("The indicator order exceeds the branch order."))
    f, g = collect(T,f_probe), collect(T,probe_norm)
    length(f) == length(g) == length(first(arc.u_coeffs)) ||
        throw(DimensionMismatch("Both probe lengths must match the state."))
    all(isfinite,f) && all(isfinite,g) || throw(ArgumentError("Give finite probes."))
    counted = _anm_problem(prob,WorkCounters())
    A, _ = evaluate_jacobian(counted,first(arc.u_coeffs),first(arc.p_coeffs))
    F = lu(A; check = false)
    issuccess(F) || throw(ArgumentError("Start the indicator at a regular state Jacobian."))
    V = [F \ f]
    μ = T[1]
    S = accumulator_precision(T)
    row = S.(g)
    den = dot(row,S.(first(V)))
    abs(den) > 16unit_roundoff(T)*norm(row)*norm(S.(first(V))) ||
        throw(ArgumentError("Choose probes with a nonzero normalization."))
    for k in 1:order
        y = F \ _anm_directional(arc,prob,V,k)
        α = T(dot(row,S.(y))/den)
        push!(μ,α)
        push!(V,α .* first(V) .- y)
    end
    return (mu_coeffs = μ, V_coeffs = V, zeros_in_arc = _anm_realzeros(μ,arc.a_end))
end

# A fixed covector preserves either the seed parameter or the transverse
# plane through an accepted predictor during Newton polishing.
function _anm_polish_tol(::Type{T},method) where {T}
    tol = T(method.tol)
    goal = isnothing(method.polish_tol) ? max(64eps(T),tol/1000) : T(method.polish_tol)
    return min(tol,goal)
end

function _anm_polish(prob, z, method, work; seed = false)
    u, p = z.u, z.p
    T = typeof(p)
    r = evaluate_residual(prob,u,p)
    e, tol = T(norm(r,Inf)), T(method.tol)
    goal = _anm_polish_tol(T,method)
    enabled = seed ? method.polish_seed : method.corrector_polish
    it, linerr = 0, zero(T)
    if enabled && e > goal
        q, s = _anm_unit(prob.metric,z.du,z.dp)
        for k in 1:10
            A, b = evaluate_jacobian(prob,u,p)
            F = _anm_factor(A,b,q,s,prob.metric,method,work)
            plane = T(metric_dot(prob.metric,q,s,u .- z.u,p-z.p))
            sol = _anm_solve(F,-r,-plane,work)
            sol.converged || break
            v, b = u .+ sol.x, p + sol.y
            f = evaluate_residual(prob,v,b)
            δ = T(norm(f,Inf))
            isfinite(δ) && δ < e || break
            u, p, r, e, it = v, b, f, δ, k
            linerr = T(sol.backward_error)
            e <= goal && break
        end
    end
    isfinite(e) && e <= tol || throw(_ANMFailure(:corrector_failed))
    return (; u,p,du=z.du,dp=z.dp), e, it, linerr
end

function _anm_point(prob,z,method,κ,prev,e,it,err,event,index)
    T = typeof(z.p)
    tu, tp = _anm_unit(prob.metric,z.du,z.dp)
    ds = isnothing(prev) ? zero(T) :
         T(metric_norm(prob.metric,z.u .- prev.state,z.p-prev.parameter))
    s = isnothing(prev) ? zero(T) : prev.arclength + ds
    verdict = assess_precision(T,method.precision_policy; condition_number=κ)
    return BranchPoint(z.u,z.p,tu,tp,s,evaluate_monitors(prob,z.u,z.p),e,zero(T),ds,
                       it,err,κ,verdict,event,index,event !== :terminal)
end

function _anm_clipped(a,h,vals,e,polished)
    return ANMArc(a.u_coeffs,a.p_coeffs,a.a_max,h,a.order,a.representation,a.use_pade,
                  a.pade_d,a.pade_d_prev,a.pade_order,a.pade_poles,a.nearest_pole,
                  a.first_real_pole,a.h_poly_defect,a.h_poly_disp,a.omitted_residual_norm,
                  vals,e,polished)
end

# A sign reversal of the bordered determinant screens for a crossing.
# Verify the rank loss and the two real tangent lines using the Hessian
# on the two-dimensional kernel, including parameter derivatives.
function _anm_bp_data(prob, z, work, tol)
    T = typeof(z.p)
    A, b = evaluate_jacobian(prob,z.u,z.p)
    n = length(z.u)
    S = _generic_svd(hcat(A,b))
    work.factorizations += 1
    τ = max(64n*eps(T),tol)*max(one(T),first(S.S))
    count(>(τ), S.S) == n-1 || return nothing
    SA = _generic_svd(A)
    work.factorizations += 1
    count(>(τ), SA.S) == n-1 || return nothing
    ψ = S.U[:,n]
    v, w = S.Vt[n,:], S.Vt[n+1,:]
    H(x) = 2dot(ψ,evaluate_taylor_jet(prob,[z.u,x[1:n]],T[z.p,x[end]],2))
    a11, a22 = H(v), H(w)
    a12 = (H(v+w)-a11-a22)/2
    disc = a12^2 - a11*a22
    disc > 64eps(T)*max(abs(a11),abs(a12),abs(a22))^2 || return nothing
    dirs = _solve_bp_tangents(prob.metric,v,w,a11,a12,a22,(z.du,z.dp))
    isempty(dirs.all) && return nothing
    return (; rank_A = n-1, rank_D = n-1, sigma_min_D = last(S.S), phi1 = v, phi2 = w,
            psi = ψ, a11, a12, a22, discriminant = disc, is_simple_bp = true,
            tangents = dirs.all, incoming_tangent = dirs.incoming,
            secondary_tangent = dirs.secondary, quadratic_residuals = dirs.residuals)
end

function _anm_branch_events!(events,prob,curve,grid,method,work)
    T = eltype(grid)
    function orientation(a)
        z = _anm_at(curve,a)
        A, b = evaluate_jacobian(prob,z.u,z.p)
        q, r = metric_covector(prob.metric,z.du,z.dp)
        work.factorizations += 1
        return last(logabsdet([A b; transpose(q) r]))
    end
    left, v = first(grid), orientation(first(grid))
    for right in @view grid[2:end]
        w = orientation(right)
        if !iszero(v) && (iszero(w) || signbit(v) != signbit(w))
            a = _anm_bisect(orientation,left,right)
            data = _anm_bp_data(prob,_anm_at(curve,a),work,T(method.tol))
            isnothing(data) || push!(events,(;a,kind=:BP,label=:BP,data))
        end
        left, v = right, w
    end
end

function _anm_events(prob,arc::ANMArc{T},curve,method,work) where {T}
    events = NamedTuple[]
    turns = _anm_turns(curve,arc.a_end)
    if method.detect_folds
        for (a,p_second) in turns
            is_quadratic_fold = isfinite(p_second) && abs(p_second) > sqrt(eps(T))
            data = (; curvature=p_second, p_second, is_quadratic_fold)
            push!(events,(;a,kind=:LP,label=:LP,data))
        end
    end
    monitors = [m for m in prob.monitors if m.active && m.event !== :none]
    if !isnothing(method.parameter_bounds)
        push!(monitors,MonitorFunction(prob.parameter_name, (u,p) -> p;
                                       event=:boundary, levels=method.parameter_bounds))
    end
    # Include speed extrema even when both boundary tests at the ends
    # of an interval have the same sign.
    n = max(16,method.samples_per_arc+1)
    grid = T[arc.a_end*(T(i)/n) for i in 0:n]
    append!(grid,first.(turns))
    sort!(unique!(grid))
    for mon in monitors, level in mon.levels
        target = T(level)
        function event(a)
            z = _anm_at(curve,a)
            return T(mon.func(z.u,z.p))-target
        end
        left, v = zero(T), event(zero(T))
        for right in @view grid[2:end]
            w = event(right)
            outward = iszero(left) && iszero(v) && mon.name === prob.parameter_name &&
                      !isnothing(method.parameter_bounds) &&
                      (target == T(first(method.parameter_bounds)) ? w < 0 : w > 0)
            if outward || (!iszero(v) && (iszero(w) || signbit(v) != signbit(w)))
                a = mon.event === :terminal ? right : _anm_bisect(event,left,right)
                data = (monitor=mon.name,level=target,event_error=abs(event(a)),
                        segment_valid=mon.event !== :terminal)
                push!(events,(;a,kind=mon.event,label=mon.name,data))
                mon.event === :special || break
            end
            left, v = right, w
        end
    end
    method.detect_branch_points && _anm_branch_events!(events,prob,curve,grid,method,work)
    sort!(events; by = x -> x.a)
    stop = findfirst(ev -> ev.kind in (:boundary,:terminal),events)
    isnothing(stop) || resize!(events,stop)
    return events
end

# A fold of the interpolant may have a small equilibrium defect but a
# larger tangent defect. When requested, correct both in the same border
# and use the local curvature to restore the zero parameter derivative.
function _anm_polish_fold(prob,z,curvature,method,work)
    T = typeof(z.p)
    scale = T(metric_norm(prob.metric,z.du,z.dp))
    q, s = _anm_unit(prob.metric,z.du,z.dp)
    goal = isnothing(method.polish_tol) ? max(64eps(T),T(method.tol)/10000) :
                                           T(method.polish_tol)
    r = evaluate_residual(prob,z.u,z.p)
    A, b = evaluate_jacobian(prob,z.u,z.p)
    e = T(norm(r,Inf))
    max(e,norm(A*z.du .+ z.dp .* b,Inf)) <= goal && return z,e,0,zero(T)
    F = _anm_factor(A,b,q,s,prob.metric,method,work)
    v = _anm_solve(F,-r,zero(T),work)
    t = _anm_solve(F,zeros(T,length(q)),scale,work)
    v.converged && t.converged || return z,e,0,zero(T)
    δ = -t.y/curvature
    abs(δ)*scale <= sqrt(T(method.tol))*max(one(T),norm(z.u,Inf)) ||
        return z,e,0,zero(T)
    u, p = z.u .+ v.x .+ δ .* t.x, z.p + v.y + δ*t.y
    residual = T(norm(evaluate_residual(prob,u,p),Inf))
    residual <= min(T(method.tol),max(goal,e)) || return z,e,0,zero(T)
    return (;u,p,du=t.x,dp=zero(T)),residual,1,T(max(v.backward_error,t.backward_error))
end

function _anm_samples!(pts,specials,prob,arc::ANMArc{T},method,work,err,κ) where {T}
    curve = _anm_curve(arc)
    events = _anm_events(prob,arc,curve,method,work)
    halt = !isempty(events) && last(events).kind in (:boundary,:terminal)
    h = halt ? last(events).a : arc.a_end
    endpoint = halt ? last(events).kind : :anm_arc
    if iszero(h)
        ev = last(events)
        i = length(pts)
        push!(specials,SpecialPoint(ev.kind,pts[i],(i,i),pts[i].residual_norm,true,ev.label,ev.data))
        return nothing, endpoint
    end
    vals = h == arc.a_end ? arc.sampled_residuals : _anm_check(prob,curve,h,method)
    isnothing(vals) && throw(_ANMFailure(:residual_failed))
    z = _anm_at(curve,h)
    e, it, linerr = last(vals), 0, err
    if !halt && method.corrector_polish && e > _anm_polish_tol(T,method)
        z, e, it, polish_err = _anm_polish(prob,z,method,work)
        linerr = max(err,polish_err)
    end
    m = method.samples_per_arc+1
    nodes = _anm_nodes(T,m)
    ie = 1
    for i in 1:m
        a = (T(i)/m)*h
        prev, index = last(pts), length(pts)+1
        if i == m
            pt = _anm_point(prob,z,method,κ,prev,e,it,linerr,endpoint,index)
        else
            sample = _anm_at(curve,a)
            res = vals[searchsortedfirst(nodes,T(i)/m)]
            pt = _anm_point(prob,sample,method,κ,prev,res,0,err,:regular,index)
        end
        while ie <= length(events) && events[ie].a <= a
            ev = events[ie]
            if ev.kind in (:terminal,:boundary)
                sp = pt
            else
                v = _anm_at(curve,ev.a)
                if ev.kind === :LP && method.corrector_polish
                    v,res,nit,le = _anm_polish_fold(prob,v,ev.data.curvature,method,work)
                else
                    res = T(norm(evaluate_residual(prob,v.u,v.p),Inf))
                    nit, le = 0, err
                end
                sp = _anm_point(prob,v,method,κ,prev,res,nit,le,ev.kind,index)
            end
            push!(specials,SpecialPoint(ev.kind,sp,(index-1,index),sp.residual_norm,
                  sp.residual_norm <= T(method.tol),ev.label,ev.data))
            ie += 1
        end
        push!(pts,pt)
    end
    return _anm_clipped(arc,h,vals,e,it>0), halt ? endpoint : :continue
end

"""
    continue_branch(prob::ZeroProblem, u0, p0, method::ANM; tangent=nothing)

Continue a one-dimensional family of zeros, returning a [`WaveBranch`](@ref).
The initial reference is the parameter direction unless a pair `(q_u,q_p)`
is supplied. A singular starting state can require a transverse state
direction. The jet residual must be analytic along the branch. Regularize
nonsmooth physics explicitly when appropriate, as discussed by
[Potier-Ferry et al. (1997)](@cite:Potier-Ferry1997), pp. 173–175.

With a direct solver each regular Taylor arc uses one bordered factorization
and `order` solves. A Krylov cache stores the matrix without factoring it.
Polishing, an initial null-space search and optional branch-point searches
add separately counted work.
Residual evaluations include the dimension check and jet calls. A condition
estimate is a lower bound based on the tangent solve. Arclength is accumulated
from the metric chords between samples. A boundary clips the arc, a terminal
event leaves its final sample invalid, and a special event allows continuation.
Folds are found from the analytic parameter derivative. Each fold records
`curvature` and `p_second` in the local tangent coordinate. The diagnostic
`is_quadratic_fold` requires a finite second derivative with magnitude
above `sqrt(eps(T))`. Sign-based monitor and branch-point searches can
miss unresolved or tangential crossings.

```jldoctest
julia> using WaveContinuation

julia> prob = ZeroProblem((u,p) -> [u[1]^3-u[1]+p]);

julia> b = continue_branch(prob, [-1.0], 0.0, ANM(; max_arcs=2, corrector_polish=false));

julia> (length(b.arcs), b.factorizations, b.linear_solves)
(2, 2, 40)
```
"""
function continue_branch(prob::ZeroProblem,u0::AbstractVector,p0::Real,method::ANM;
                         tangent=nothing)
    T = float(promote_type(eltype(u0),typeof(p0)))
    u, p = collect(T,u0), T(p0)
    all(isfinite,u) && isfinite(p) || throw(ArgumentError("Give a finite initial point."))
    if !isnothing(method.parameter_bounds)
        lo, hi = method.parameter_bounds
        lo <= p <= hi || throw(ArgumentError("The initial parameter lies outside the bounds."))
    end
    work = WorkCounters()
    model = _anm_problem(prob,work)
    dim = problem_dimension(model,u,p)
    dim.expected_dimension == 1 || throw(ArgumentError("ANM requires a one-dimensional family."))
    q, r = isnothing(tangent) ? (zeros(T,length(u)), T(method.direction)) :
                                (collect(T,tangent[1]), T(tangent[2]))
    length(q) == length(u) || throw(DimensionMismatch("The tangent length differs from the state."))
    q, r = _anm_unit(prob.metric,q,r)
    seed, e, it, linerr = _anm_polish(model,(;u,p,du=q,dp=r),method,work; seed=true)
    u, p = seed.u, seed.p
    pts = BranchPoint{T}[]
    specials = SpecialPoint{T}[]
    arcs = ANMArc{T,Vector{T}}[]
    status = :max_arcs
    for i in 1:method.max_arcs
        try
            U, P, defect, err, κ = _anm_coefficients(model,u,p,q,r,prob.metric,method,work;
                                                   auto_reference=i == 1 && isnothing(tangent))
            z0 = (;u,p,du=U[2],dp=P[2])
            if isempty(pts)
                push!(pts,_anm_point(model,z0,method,κ,nothing,e,it,max(err,linerr),:init,1))
            else
                # Replace the interpolated endpoint tangent by the solution
                # at the new base, reusing the solve for the first coefficient.
                base = last(pts)
                pts[end] = _anm_point(model,z0,method,κ,pts[end-1],base.residual_norm,
                                      base.newton_iters,max(err,base.linear_residual),base.event,base.index)
            end
            arc = _anm_build(model,U,P,defect,method,prob.metric)
            accepted, outcome = _anm_samples!(pts,specials,model,arc,method,work,err,κ)
            isnothing(accepted) || push!(arcs,accepted)
            if outcome !== :continue
                status = outcome
                break
            end
            pt = last(pts)
            u, p = pt.state, pt.parameter
            q, r = pt.tangent_state, pt.tangent_param
        catch ex
            ex isa _ANMFailure || rethrow()
            status = ex.status
            break
        end
    end
    s = isempty(pts) ? zero(T) : last(pts).arclength
    metadata = (dimension=dim, arclength=s)
    return WaveBranch(pts,specials,arcs,method,status,prob.parameter_name,work.factorizations,
                      work.linear_solves,work.residual_evals,metadata)
end
