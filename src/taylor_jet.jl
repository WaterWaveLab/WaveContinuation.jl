# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)

# LinearAlgebra and WaterWaveBase imports needed here: none.
export jet_order, jet_eval, jet_deriv

"""
    ContinuationJet(coeffs)
    ContinuationJet(value, [derivative,] order)

Represent a scalar series in a real continuation coordinate. The entries
of `coeffs` are the ordinary coefficients in ascending degree, including
the constant term. The coefficient of degree `k` is the derivative divided
by `k!`. Arithmetic retains the larger operand order and extends the other
operand by zeros. The elementary recurrences follow
[Hairer, Nørsett and Wanner (1993)](@cite:Hairer1993a), pp. 47–49.

The constant and linear constructors allocate through the requested order.
Give a strictly positive order for a linear ray. Division and non-integral
powers require a nonzero constant term. Real absolute value at zero is
rejected because a Taylor expansion need not exist there.

```jldoctest
julia> using WaveContinuation

julia> x = ContinuationJet(0.0, 1.0, 3);

julia> sin(x).coeffs == [0, 1, 0, -1/6]
true
```
"""
struct ContinuationJet{T<:Number} <: Number
    coeffs::Vector{T}
    function ContinuationJet{T}(c::Vector{T}) where {T<:Number}
        isempty(c) && throw(ArgumentError("Give at least a constant coefficient."))
        new{T}(c)
    end
end

ContinuationJet(c::AbstractVector{T}) where {T<:Number} = ContinuationJet{T}(collect(c))
function ContinuationJet(x::T, order::Integer) where {T<:Number}
    n = _check_positive_int("order", order; min_val = 0)
    c = zeros(T, n + 1)
    c[1] = x
    return ContinuationJet{T}(c)
end

function ContinuationJet(x::Number, dx::Number, order::Integer)
    _check_positive_int("order", order)
    v, d = promote(x, dx)
    j = ContinuationJet(v, order)
    j.coeffs[2] = d
    return j
end

function Base.show(io::IO, j::ContinuationJet{T}) where {T}
    print(io, "ContinuationJet{", T, "}(order=", jet_order(j), ", value=")
    show(io, first(j.coeffs))
    print(io, ")")
end

"""
    jet_order(j::ContinuationJet)

Return the highest stored degree, counting even a zero leading coefficient.
This convention preserves the residual slot of
[Karkar (2012)](@cite:Karkar2012), pp. 36–38.

```jldoctest
julia> using WaveContinuation

julia> jet_order(ContinuationJet(2.0, 20))
20
```
"""
jet_order(j::ContinuationJet) = length(j.coeffs) - 1

"""
    jet_coeff(j, k)

Read the coefficient of nonnegative degree `k`, extending by zero as in the
series arithmetic of [Hairer et al. (1993)](@cite:Hairer1993a).
An ordinary scalar represents a constant series.

```jldoctest
julia> using WaveContinuation

julia> jet_coeff(exp(ContinuationJet(0.0, 1.0, 2)), 2)
0.5
```
"""
@inline function jet_coeff(j::ContinuationJet{T}, k::Integer) where {T}
    k >= 0 || throw(DomainError(k, "Give a nonnegative degree."))
    return k > jet_order(j) ? zero(T) : j.coeffs[k + 1]
end
@inline function jet_coeff(x::Number, k::Integer)
    k >= 0 || throw(DomainError(k, "Give a nonnegative degree."))
    return iszero(k) ? x : zero(x)
end

"""
    jet_eval(j, a)

Evaluate the stored polynomial at `a` by nested multiplication, with the
ascending convention of [Najah et al. (1998)](@cite:Najah1998), p. 33.

```jldoctest
julia> using WaveContinuation

julia> jet_eval(ContinuationJet([1, 2, 3]), 2)
17
```
"""
function jet_eval(j::ContinuationJet, a::Number)
    y = last(j.coeffs)
    for i in jet_order(j):-1:1
        y = y * a + j.coeffs[i]
    end
    return y
end

"""
    jet_deriv(j, a)

Evaluate the derivative with respect to the local coordinate used by
[Karkar (2012)](@cite:Karkar2012), p. 38.

```jldoctest
julia> using WaveContinuation

julia> jet_deriv(ContinuationJet([1, 2, 3]), 2)
14
```
"""
function jet_deriv(j::ContinuationJet, a::Number)
    y = zero(first(j.coeffs) * a)
    for k in jet_order(j):-1:1
        y = y * a + k * j.coeffs[k + 1]
    end
    return y
end

Base.zero(::Type{ContinuationJet{T}}) where {T} = ContinuationJet(zero(T), 0)
Base.one(::Type{ContinuationJet{T}}) where {T} = ContinuationJet(one(T), 0)
Base.zero(j::ContinuationJet) = ContinuationJet(zero(first(j.coeffs)), jet_order(j))
Base.one(j::ContinuationJet) = ContinuationJet(one(first(j.coeffs)), jet_order(j))
Base.iszero(j::ContinuationJet) = all(iszero, j.coeffs)
Base.isfinite(j::ContinuationJet) = all(isfinite, j.coeffs)
Base.convert(::Type{ContinuationJet{T}}, j::ContinuationJet{T}) where {T} = j
Base.convert(::Type{ContinuationJet{T}}, j::ContinuationJet) where {T} =
    ContinuationJet{T}(convert(Vector{T}, j.coeffs))
Base.convert(::Type{ContinuationJet{T}}, x::Number) where {T} =
    ContinuationJet(convert(T, x), 0)
ContinuationJet{T}(x::Number) where {T<:Number} = convert(ContinuationJet{T}, x)
Base.promote_rule(::Type{ContinuationJet{T}}, ::Type{ContinuationJet{S}}) where {T,S} =
    ContinuationJet{promote_type(T,S)}
Base.promote_rule(::Type{ContinuationJet{T}}, ::Type{S}) where {T,S<:Number} =
    ContinuationJet{promote_type(T,S)}

Base.:+(x::ContinuationJet) = x
Base.:-(x::ContinuationJet) = ContinuationJet{eltype(x.coeffs)}(-x.coeffs)
function _jet_add(op, x::ContinuationJet{T}, y::ContinuationJet{S}) where {T,S}
    n = max(jet_order(x), jet_order(y))
    c = [op(jet_coeff(x, k), jet_coeff(y, k)) for k in 0:n]
    return ContinuationJet{eltype(c)}(c)
end
Base.:+(x::ContinuationJet, y::ContinuationJet) = _jet_add(+, x, y)
Base.:-(x::ContinuationJet, y::ContinuationJet) = _jet_add(-, x, y)

function Base.:*(x::ContinuationJet{T}, y::ContinuationJet{S}) where {T,S}
    m, n = jet_order(x), jet_order(y)
    U = typeof(first(x.coeffs) * first(y.coeffs))
    c = Vector{U}(undef, max(m, n) + 1)
    @inbounds for k in 0:max(m, n)
        s = zero(U)
        for i in max(0, k-n):min(k, m)
            s += x.coeffs[i+1] * y.coeffs[k-i+1]
        end
        c[k+1] = s
    end
    return ContinuationJet{U}(c)
end

function Base.:/(x::ContinuationJet, y::ContinuationJet)
    y0 = first(y.coeffs)
    iszero(y0) && throw(DomainError(y0, "The constant denominator must be nonzero."))
    n = max(jet_order(x), jet_order(y))
    z = ContinuationJet(first(x.coeffs) / y0, n)
    for k in 1:n
        s = jet_coeff(x, k)
        for i in 1:min(k, jet_order(y))
            s -= y.coeffs[i+1] * z.coeffs[k-i+1]
        end
        z.coeffs[k+1] = s / y0
    end
    return z
end
Base.inv(x::ContinuationJet) = one(x) / x

function Base.:^(x::ContinuationJet, k::Integer)
    # Halving the signed exponent avoids negating typemin(Int).
    y = k < 0 ? inv(x) : x
    z = one(y)
    while !iszero(k)
        isodd(k) && (z *= y)
        k = div(k, 2)
        iszero(k) || (y *= y)
    end
    return z
end
Base.:^(x::ContinuationJet, k::Bool) = k ? x : one(x)

function _jet_power(x::ContinuationJet, β::Real, y0)
    x0 = first(x.coeffs)
    iszero(x0) && throw(DomainError(x0, "A fractional power needs a nonzero constant term."))
    y = ContinuationJet(y0, jet_order(x))
    for k in 1:jet_order(x)
        s = zero(y0)
        for i in 1:k
            s += ((β + 1)*i - k) * x.coeffs[i+1] * y.coeffs[k-i+1]
        end
        y.coeffs[k+1] = s / (k * x0)
    end
    return y
end
function _jet_real_power(x::ContinuationJet, β::Real)
    isinteger(β) && return x^Integer(β)
    return _jet_power(x, β, first(x.coeffs)^β)
end
Base.:^(x::ContinuationJet, β::Real) = _jet_real_power(x, β)
Base.:^(x::ContinuationJet, β::Rational) = _jet_real_power(x, β)
Base.sqrt(x::ContinuationJet) = _jet_power(x, 1//2, sqrt(first(x.coeffs)))

function Base.exp(x::ContinuationJet)
    y = ContinuationJet(exp(first(x.coeffs)), jet_order(x))
    for k in 1:jet_order(x)
        s = zero(first(y.coeffs))
        for i in 1:k
            s += i * x.coeffs[i+1] * y.coeffs[k-i+1]
        end
        y.coeffs[k+1] = s / k
    end
    return y
end

function Base.log(x::ContinuationJet)
    x0 = first(x.coeffs)
    iszero(x0) && throw(DomainError(x0, "The logarithm needs a nonzero constant term."))
    y = ContinuationJet(log(x0), jet_order(x))
    for k in 1:jet_order(x)
        s = k * x.coeffs[k+1]
        for i in 1:k-1
            s -= i * y.coeffs[i+1] * x.coeffs[k-i+1]
        end
        y.coeffs[k+1] = s / (k * x0)
    end
    return y
end

function _jet_pair(x::ContinuationJet, s0, c0, sign)
    n = jet_order(x)
    s, c = ContinuationJet(s0, n), ContinuationJet(c0, n)
    for k in 1:n
        a, b = zero(s0), zero(c0)
        for i in 1:k
            v = i * x.coeffs[i+1]
            a += v * c.coeffs[k-i+1]
            b += v * s.coeffs[k-i+1]
        end
        s.coeffs[k+1], c.coeffs[k+1] = a / k, sign * b / k
    end
    return s, c
end
Base.sincos(x::ContinuationJet) = _jet_pair(x, sincos(first(x.coeffs))..., -1)
Base.sin(x::ContinuationJet) = first(sincos(x))
Base.cos(x::ContinuationJet) = last(sincos(x))
function Base.tan(x::ContinuationJet)
    s, c = sincos(x)
    return s / c
end
_jet_hyperbolic(x) = _jet_pair(x, sinh(first(x.coeffs)), cosh(first(x.coeffs)), 1)
Base.sinh(x::ContinuationJet) = first(_jet_hyperbolic(x))
Base.cosh(x::ContinuationJet) = last(_jet_hyperbolic(x))

# Differentiate tanh directly. Dividing sinh by cosh overflows in deep water.
function Base.tanh(x::ContinuationJet)
    n = jet_order(x)
    y0 = tanh(first(x.coeffs))
    y = ContinuationJet(y0, n)
    g = ContinuationJet(one(y0) - y0^2, n)
    for k in 1:n
        s = zero(y0)
        for i in 1:k
            s += i * x.coeffs[i+1] * g.coeffs[k-i+1]
        end
        y.coeffs[k+1] = s / k
        k == n && break
        t = zero(y0)
        for i in 0:k
            t -= y.coeffs[i+1] * y.coeffs[k-i+1]
        end
        g.coeffs[k+1] = t
    end
    return y
end

Base.real(x::ContinuationJet) = ContinuationJet(real.(x.coeffs))
Base.imag(x::ContinuationJet) = ContinuationJet(imag.(x.coeffs))
Base.conj(x::ContinuationJet) = ContinuationJet(conj.(x.coeffs))
Base.abs2(x::ContinuationJet) = real(conj(x) * x)
function Base.abs(x::ContinuationJet{<:Real})
    x0 = first(x.coeffs)
    iszero(x0) && throw(DomainError(x0, "The absolute value is nonsmooth at zero."))
    return x0 < 0 ? -x : x
end
Base.abs(x::ContinuationJet) = sqrt(abs2(x))

# The Taylor callback consumes a tuple of state vectors and a tuple of
# parameter coefficients. Reuse staged residual assembly for all other rows.
function _jet_inputs(u, p, degree)
    length(u) >= degree && length(p) >= degree ||
        throw(DimensionMismatch("Supply all coefficients through degree $(degree-1)."))
    n = length(first(u))
    all(j -> length(u[j]) == n, 1:degree) ||
        throw(DimensionMismatch("All state coefficients must have the same length."))
    T = eltype(p)
    uj = [ContinuationJet(zero(T), degree) for _ in 1:n]
    pj = ContinuationJet(zero(T), degree)
    for j in 1:degree
        for i in 1:n
            uj[i].coeffs[j] = u[j][i]
        end
        pj.coeffs[j] = p[j]
    end
    return uj, pj
end

function _jet_callback(taylor, u, p::ContinuationJet{T}) where {T}
    n = jet_order(p)
    us = ntuple(k -> [jet_coeff(x, k-1) for x in u], n+1)
    result = taylor(us, Tuple(p.coeffs))
    length(result) == n+1 || throw(DimensionMismatch("Return one residual vector per degree, including zero."))
    all(r -> length(r) == length(first(result)), result) ||
        throw(DimensionMismatch("Taylor residual coefficients must have equal lengths."))
    return [ContinuationJet{T}(T[r[i] for r in result]) for i in eachindex(first(result))]
end

"""
    evaluate_taylor_jet(prob, u_coeffs, p_coeffs, degree)

Extract the order-`degree` nonlinear term of a staged residual. Supply
coefficients starting at degree zero. The requested input slot is set to
zero even if the supplied series already contains a value there. The
coefficient of the missing unknown is exactly the base Jacobian, as in
[Karkar (2012)](@cite:Karkar2012), equations (2.13) and (2.18)–(2.19).
A custom `prob.taylor` takes two tuples in ascending order and returns a
tuple of base residual vectors, including degree zero.

```jldoctest
julia> using WaveContinuation

julia> prob = ZeroProblem((u,p) -> [u[1]^2 - p]);

julia> evaluate_taylor_jet(prob, [[1.0], [3.0]], [1.0, 6.0], 2)
1-element Vector{Float64}:
 9.0
```
"""
function evaluate_taylor_jet(prob::ZeroProblem, u_coeffs::Vector{Vector{T}},
                             p_coeffs::Vector{T}, degree::Int) where {T<:Number}
    _check_positive_int("degree", degree)
    u, p = _jet_inputs(u_coeffs, p_coeffs, degree)
    if isnothing(prob.taylor)
        r = evaluate_residual(prob, u, p)
    else
        staged = ZeroProblem((v, q) -> _jet_callback(prob.taylor, v, q);
                             parameter_name = prob.parameter_name, monitors = prob.monitors,
                             symmetry_freezer = prob.symmetry_freezer, unfolding = prob.unfolding,
                             problem_factory = prob.problem_factory)
        r = evaluate_residual(staged, u, p)
    end
    return T[jet_coeff(x, degree) for x in r]
end
