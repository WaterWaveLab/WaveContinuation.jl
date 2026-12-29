# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)

# LinearAlgebra: I, UpperTriangular, dot, issuccess, lu, mul!, norm, opnorm, svd.
# WaterWaveBase: accumulator_precision, unit_roundoff. Transposition uses Base.transpose.
using LinearAlgebra: I, UpperTriangular, dot, issuccess, lu, mul!, norm, opnorm, svd
using WaterWaveBase: accumulator_precision, unit_roundoff

"""
    AbstractBorderedSolver

Choose a method for solving the real equations `Ax + By = f` and
`Cᵀx + D₀y = g`. A continuation constraint can make this pair uniquely
solvable even at a fold where `A` loses rank. See [Keller (1986)](@cite:Keller1986),
pp. 66–70, and [Govaerts (2000)](@cite:Govaerts2000), p. 61, Eqs. (3.36)–(3.37).

```jldoctest
julia> using WaveContinuation

julia> BEMBordered() isa AbstractBorderedSolver
true
```
"""
abstract type AbstractBorderedSolver end

"""
    DirectBordered(; check_residual = true)

Factor the entire bordered matrix by pivoted LU. A singular core can
have a regular border, as in [Cliffe et al. (2000)](@cite:Cliffe2000),
p. 51, Lemma 3.1. Small pivots in the core or the full system select an
SVD of the full matrix. A numerically singular full matrix returns a
truncated minimum-norm estimate with `converged = false`, even for
consistent data. Disabling the residual check only disables the acceptance
threshold. The residuals are always reported.

```jldoctest
julia> using WaveContinuation

julia> r = bordered_solve(zeros(1,1), [1.0], [1.0], 0.0, [2.0], 3.0; solver = DirectBordered());

julia> r.converged && r.x ≈ [3.0] && r.y ≈ 2.0
true
```
"""
struct DirectBordered <: AbstractBorderedSolver
    check_residual::Bool
end
DirectBordered(; check_residual::Bool = true) = DirectBordered(check_residual)

"""
    BEDBordered(; check_residual = true)

Use Doolittle elimination from [Govaerts (2000)](@cite:Govaerts2000),
p. 63, Eq. (3.45) and Algorithm BED, one border at a time. The transpose
solve gives the border variable first. Close to a singular core the
subsequent state solve can lose accuracy. Inspect `converged` and both
residuals before using the answer.

```jldoctest
julia> using WaveContinuation

julia> r = bordered_solve(ones(1,1), [1.0], [1.0], 0.0, [3.0], 1.0; solver = BEDBordered());

julia> (r.x, r.y)
([1.0], 2.0)
```
"""
struct BEDBordered <: AbstractBorderedSolver
    check_residual::Bool
end
BEDBordered(; check_residual::Bool = true) = BEDBordered(check_residual)

"""
    BECBordered(; check_residual = true)

Apply Crout elimination from [Govaerts (2000)](@cite:Govaerts2000),
p. 63, Eq. (3.46) and Algorithm BEC. Solve the core first and subtract
the border contribution on the return sweep. Cancellation can corrupt
both answers near a fold. The residual check detects a poor result without
changing the method.

```jldoctest
julia> using WaveContinuation

julia> r = bordered_solve(ones(1,1), [1.0], [1.0], 0.0, [3.0], 1.0; solver = BECBordered());

julia> (r.x, r.y)
([1.0], 2.0)
```
"""
struct BECBordered <: AbstractBorderedSolver
    check_residual::Bool
end
BECBordered(; check_residual::Bool = true) = BECBordered(check_residual)

"""
    BEMBordered(; check_residual = true, fallback = true, refine = 0)

Combine the Doolittle estimate with one Crout correction at each border.
The eleven steps of Algorithm BEM and the wider recursion BEMW are given
by [Govaerts (2000)](@cite:Govaerts2000), pp. 65–66. The two independently
evaluated denominators exchange roles in the transpose problem.

Choose `refine ⩾ 0` for additional corrections of the complete residual.
Enable `fallback` to switch to [`DirectBordered`](@ref) on a failed core
solve, severe cancellation in a denominator or a failed accuracy check.
Without fallback the result flags failure. The default check uses the
normwise backward error of the original system.

```jldoctest
julia> using WaveContinuation

julia> r = bordered_solve(ones(1,1), [2.0], [1.0], 0.0, [5.0], 1.0; solver = BEMBordered(refine = 1));

julia> (r.x, r.y, r.converged)
([1.0], 2.0, true)
```
"""
struct BEMBordered <: AbstractBorderedSolver
    check_residual::Bool
    fallback::Bool
    refine::Int
    function BEMBordered(check_residual::Bool, fallback::Bool, refine::Int)
        refine >= 0 || throw(ArgumentError("The refinement count must be nonnegative."))
        return new(check_residual, fallback, refine)
    end
end
BEMBordered(; check_residual::Bool = true, fallback::Bool = true, refine::Int = 0) =
    BEMBordered(check_residual, fallback, refine)

"""
    KrylovBordered(; restart = 30, maxiter = 200, rtol = nothing, atol = nothing,
                     preconditioner = nothing, reorthogonalize = true)

Solve the coupled system with restarted right-preconditioned GMRES.
The Arnoldi iteration and plane rotations follow [Saad and Schultz (1986)](@cite:Saad1986),
pp. 859–862, Algorithms 3–4. The action includes the constraint as in
[Dijkstra et al. (2014)](@cite:ADijkstra2014), pp. 10–12, Eqs. (3.4)–(3.8).

Supply a fixed inverse action `P(v,y)` returning a pair, a function of a
packed vector, or a matrix to solve against. A custom action must match
the requested orientation. Both iteration limits must be positive. Stop
when the recomputed Euclidean residual is at most the larger of `atol`
and `rtol` times the right-hand side norm. The defaults are zero absolute
tolerance and 32 units of roundoff relative tolerance. The relative
tolerance must lie in `[0,1)`. The absolute tolerance must be nonnegative.

```jldoctest
julia> using WaveContinuation

julia> op = (v, y) -> ([v[1] + y], v[1]);

julia> r = bordered_solve(op, [3.0], 1.0; solver = KrylovBordered(restart = 2));

julia> r.converged && r.x ≈ [1.0] && r.y ≈ 2.0
true
```
"""
struct KrylovBordered{R,A,P} <: AbstractBorderedSolver
    restart::Int
    maxiter::Int
    rtol::R
    atol::A
    preconditioner::P
    reorthogonalize::Bool
    function KrylovBordered(; restart::Int = 30, maxiter::Int = 200,
                            rtol = nothing, atol = nothing, preconditioner = nothing,
                            reorthogonalize::Bool = true)
        restart > 0 && maxiter > 0 ||
            throw(ArgumentError("Both restart and maxiter must be positive."))
        for t in (rtol, atol)
            isnothing(t) && continue
            t isa Real && !(t isa Bool) && isfinite(t) && t >= 0 ||
                throw(ArgumentError("Tolerances must be finite nonnegative real numbers."))
        end
        isnothing(rtol) || rtol < 1 || throw(ArgumentError("Use rtol below one."))
        return new{typeof(rtol),typeof(atol),typeof(preconditioner)}(
            restart, maxiter, rtol, atol, preconditioner, reorthogonalize)
    end
end

Base.show(io::IO, s::Union{DirectBordered,BEDBordered,BECBordered}) =
    print(io, nameof(typeof(s)), "(check_residual=", s.check_residual, ")")
Base.show(io::IO, s::BEMBordered) =
    print(io, "BEMBordered(check_residual=", s.check_residual,
          ", fallback=", s.fallback, ", refine=", s.refine, ")")
Base.show(io::IO, s::KrylovBordered) =
    print(io, "KrylovBordered(restart=", s.restart, ", maxiter=", s.maxiter,
          ", preconditioned=", !isnothing(s.preconditioner), ")")

"""
    BorderedSolveResult{T,VX,VY}

Read the state `x` and border `y` in the solution precision. The fields
`residual_x` and `residual_y` are the infinity norms of the two residual
blocks. The dimensionless `backward_error` follows [Higham (2002)](@cite:Higham2002),
p. 120, Theorem 7.1. All three diagnostics use the accumulator type `T`.
Check `converged` before using the solution. The field `iterations` counts
Krylov steps or the initial solve and accepted refinement steps. The fields
`method` and `used_fallback` describe the actual solve.

```jldoctest
julia> using WaveContinuation

julia> r = bordered_solve(ones(1,1), [1.0], [1.0], 0.0, [3.0], 1.0);

julia> (r isa BorderedSolveResult, r.converged, r.backward_error)
(true, true, 0.0)
```
"""
struct BorderedSolveResult{T,VX,VY}
    x::VX
    y::VY
    residual_x::T
    residual_y::T
    backward_error::T
    converged::Bool
    iterations::Int
    method::Symbol
    used_fallback::Bool
end
Base.show(io::IO, r::BorderedSolveResult) =
    print(io, "BorderedSolveResult(", r.method, ", converged=", r.converged,
          ", iterations=", r.iterations, ", backward_error=", r.backward_error,
          ", used_fallback=", r.used_fallback, ")")

# Store the assembled matrix once. All work vectors belong to the current solve.
"""
    BorderedFactorization

Reuse the matrix, core factors and border data at a fixed continuation
point. Each application of BEMW takes one core solve and `O(m n + m²)`
additional vector work, as in [Govaerts (2000)](@cite:Govaerts2000), p. 66.
Residual verification also costs one multiplication by the original matrix.
Rebuild the factors when any coefficient, scale or working precision changes.

```jldoctest
julia> using WaveContinuation

julia> F = factorize_bordered(ones(1,1), [2.0], [1.0], 0.0);

julia> F isa BorderedFactorization
true
```
"""
struct BorderedFactorization{T,R,S,F}
    matrix::Matrix{T}
    n::Int
    scalar::Bool
    solver::S
    factors::F
    norm_forward::R
    norm_transpose::R
    method::Symbol
    used_fallback::Bool
end
Base.show(io::IO, F::BorderedFactorization) =
    print(io, "BorderedFactorization(", F.method, ", n=", F.n,
          ", m=", size(F.matrix, 1) - F.n, ")")

_border_eltype(x::Number) = typeof(x)
_border_eltype(x::AbstractArray) = eltype(x)
function _border_type(args...)
    T = float(promote_type(map(_border_eltype, args)...))
    isconcretetype(T) && T <: AbstractFloat ||
        throw(ArgumentError("Use real floating-point data for a bordered system."))
    return T
end

function _border_finite(x)
    all(isfinite, x) || throw(ArgumentError("Bordered data must be finite."))
    return x
end

function _border_matrix(::Type{T}, A, B, C, D) where {T}
    n = size(A, 1)
    n > 0 && size(A) == (n, n) ||
        throw(DimensionMismatch("The core must be a nonempty square matrix."))
    scalar = D isa Number
    if scalar
        B isa AbstractVector && C isa AbstractVector && length(B) == length(C) == n ||
            throw(DimensionMismatch("A scalar border requires two vectors of core length."))
        M = [Matrix{T}(A) Vector{T}(B); Base.transpose(Vector{T}(C)) T(D)]
    else
        m = size(D, 1)
        m > 0 && size(D) == (m, m) && size(B) == size(C) == (n, m) ||
            throw(DimensionMismatch("Expected two n by m borders and a square nonempty corner."))
        M = [Matrix{T}(A) Matrix{T}(B); Base.transpose(Matrix{T}(C)) Matrix{T}(D)]
    end
    return _border_finite(M), n, scalar
end

function _border_pack(::Type{T}, f, g, n, m, scalar) where {T}
    f isa AbstractVector && length(f) == n ||
        throw(DimensionMismatch("The state block must be a vector of length $n."))
    valid = scalar ? g isa Real : g isa AbstractVector && length(g) == m
    valid || throw(DimensionMismatch("The border block must match the corner of width $m."))
    return _border_finite(vcat(Vector{T}(f), scalar ? T(g) : Vector{T}(g)))
end

_border_pair(z, n, scalar) = (z[1:n], scalar ? z[n+1] : z[n+1:end])

function _border_result(z, n, scalar, err, ok, it, method, fallback)
    x, y = _border_pair(z, n, scalar)
    return BorderedSolveResult(x, y, err.residual_x, err.residual_y,
                               err.backward_error, ok, it, method, fallback)
end

# Carry out the multiplication itself in the accumulator type, including for Float32.
function _border_apply(M, z::AbstractVector{R}) where {R}
    eltype(M) === R && return M * z
    y = zeros(R, size(M, 1))
    for j in axes(M, 2), i in axes(M, 1)
        y[i] += R(M[i,j]) * z[j]
    end
    return y
end

function _border_errors(r, z, b, n, a)
    R = eltype(r)
    rx = norm(view(r, 1:n), Inf)
    ry = norm(view(r, n+1:length(r)), Inf)
    ρ = max(rx, ry)
    xnorm, bnorm = norm(z, Inf), norm(b, Inf)
    η = if !isfinite(ρ) || !isfinite(xnorm) || !isfinite(a) || !isfinite(bnorm)
        R(Inf)
    elseif iszero(ρ)
        zero(R)
    elseif iszero(a) || iszero(xnorm)
        iszero(bnorm) ? R(Inf) : ρ / bnorm
    else
        # Scale all terms by 2^(-e) before addition. Split the shift at
        # the exponent of ‖z‖ so neither a*‖z‖ nor 2^(-e) is formed.
        ex = exponent(xnorm)
        e = max(exponent(a) + ex, exponent(ρ))
        iszero(bnorm) || (e = max(e, exponent(bnorm)))
        den = ldexp(a, ex-e) * ldexp(xnorm, -ex) + ldexp(bnorm, -e)
        iszero(den) ? R(Inf) : ldexp(ρ, -e) / den
    end
    return (; residual_x = rx, residual_y = ry, backward_error = η)
end

"""
    rigal_gaches_error(A, B, C, D0, x, y, f, g)
    rigal_gaches_error(rx, ry, x, y, f, g, op_norm_est)

Measure both uneliminated residuals and the normwise relative backward
error of Rigal and Gaches, as given by [Higham (2002)](@cite:Higham2002),
p. 120, Theorem 7.1, Eqs. (7.1)–(7.2). Use the infinity norm on both
blocks and its induced maximum absolute row sum on the full matrix.
The denominator is `‖M‖∞ ‖(x,y)‖∞ + ‖(f,g)‖∞`. Binary scaling protects
the ratio when this product or sum exceeds the accumulator range. The
residual and norms themselves must be representable. A zero residual
returns zero. The operator form accepts residual vectors and a finite
nonnegative estimate of `‖M‖∞`, so its backward error is an estimate.
The named fields are `residual_x`, `residual_y` and `backward_error`.

```jldoctest
julia> using WaveContinuation

julia> e = rigal_gaches_error(ones(1,1), [1.0], [1.0], 0.0, [1.0], 2.0, [3.0], 1.0);

julia> (e.residual_x, e.residual_y, e.backward_error)
(0.0, 0.0, 0.0)
```
"""
function rigal_gaches_error(A, B, C, D0, x, y, f, g)
    R = accumulator_precision(_border_type(A, B, C, D0, x, y, f, g))
    M, n, scalar = _border_matrix(R, A, B, C, D0)
    m = size(M, 1) - n
    z = _border_pack(R, x, y, n, m, scalar)
    b = _border_pack(R, f, g, n, m, scalar)
    return _border_errors(b - M*z, z, b, n, opnorm(M, Inf))
end

function _border_norm_est(::Type{R}, a) where {R}
    a isa Real && !(a isa Bool) && isfinite(a) && a >= 0 && isfinite(R(a)) ||
        throw(ArgumentError("The operator norm estimate must be finite and nonnegative."))
    return R(a)
end

function rigal_gaches_error(rx, ry, x, y, f, g, op_norm_est)
    R = accumulator_precision(_border_type(rx, ry, x, y, f, g, op_norm_est))
    n, m, scalar = length(f), length(g), g isa Number
    n > 0 && m > 0 || throw(DimensionMismatch("Both blocks must be nonempty."))
    r = _border_pack(R, rx, ry, n, m, scalar)
    z = _border_pack(R, x, y, n, m, scalar)
    b = _border_pack(R, f, g, n, m, scalar)
    return _border_errors(r, z, b, n, _border_norm_est(R, op_norm_est))
end

# The generic one-sided Jacobi SVD uses pairwise column rotations, as in
# Björck, Numerical Methods in Matrix Computations (2015), pp. 536–537,
# Eq. (3.6.16). The standard library has no real BigFloat SVD on Julia 1.10.
# Accumulating V avoids squaring the condition number in a global Gram matrix.
struct _BorderSVD{R}
    U::Matrix{R}
    σ::Vector{R}
    V::Matrix{R}
    rank::Int
end

function _border_rotate!(a, b, c, s)
    for k in eachindex(a, b)
        x, y = a[k], b[k]
        a[k], b[k] = c*x - s*y, s*x + c*y
    end
end

function _border_jacobi(M::Matrix{R}) where {R}
    n = size(M, 2)
    scale = maximum(abs, M)
    X = iszero(scale) ? copy(M) : M ./ scale
    V = Matrix{R}(I, n, n)
    tol = R(n) * unit_roundoff(R)
    # Tiny columns are already below the numerical rank threshold.
    for sweep in 1:max(30, 6n)
        rotated = false
        for j in 2:n, i in 1:j-1
            p, q = view(X, :, i), view(X, :, j)
            a, b = dot(p, p), dot(q, q)
            min(a, b) <= tol^2 && continue
            d = dot(p, q)
            abs(d) <= tol * sqrt(a) * sqrt(b) && continue
            τ = (b - a) / (2d)
            t = copysign(inv(abs(τ) + hypot(one(R), τ)), τ)
            c = inv(hypot(one(R), t))
            s = c * t
            _border_rotate!(p, q, c, s)
            _border_rotate!(view(V, :, i), view(V, :, j), c, s)
            rotated = true
        end
        if !rotated
            σ = [norm(col) for col in eachcol(X)]
            for j in 1:n
                iszero(σ[j]) || (view(X, :, j) ./= σ[j])
            end
            perm = sortperm(σ; rev = true)
            return X[:, perm], scale .* σ[perm], V[:, perm]
        end
    end
    throw(ArgumentError("The generic bordered SVD failed to orthogonalize its columns."))
end

function _border_svd(M::AbstractMatrix{T}) where {T}
    R = accumulator_precision(T)
    if R === Float64 || R === Float32
        F = svd(Matrix{R}(M))
        U, σ, V = F.U, F.S, Matrix(F.V)
    else
        U, σ, V = _border_jacobi(Matrix{R}(M))
    end
    cutoff = R(size(M, 1)) * R(unit_roundoff(T)) * first(σ)
    return _BorderSVD(U, σ, V, count(>(cutoff), σ))
end

function _border_pinv(F::_BorderSVD{R}, b, tr = false) where {R}
    U, V = tr ? (F.V, F.U) : (F.U, F.V)
    idx = 1:F.rank
    c = Base.transpose(view(U, :, idx)) * Vector{R}(b)
    c ./= view(F.σ, idx)
    return view(V, :, idx) * c
end

function _border_weak_pivot(L, A)
    issuccess(L) && all(isfinite, L.factors) || return true
    T = eltype(A)
    t = T(size(A, 1)) * unit_roundoff(T) * maximum(abs, A)
    return any(i -> abs(L.factors[i,i]) <= t, axes(A, 1))
end

# Only the first n+i-1 entries of columns i of V and W are used.
struct _BorderElimination{L,T,R}
    core::L
    V::Matrix{T}
    W::Matrix{T}
    δ::Vector{R}
    δstar::Vector{R}
end

function _border_dot(::Type{R}, x, y) where {R}
    acc = zero(R)
    for i in eachindex(x, y)
        acc += R(x[i]) * R(y[i])
    end
    return acc
end

function _border_denominator(::Type{R}, d, c, v) where {R}
    s, scale = zero(R), abs(R(d))
    for j in eachindex(c, v)
        a = R(c[j]) * R(v[j])
        s += a
        scale += abs(a)
    end
    return R(d) - s, scale
end

# Descend through the outer rows, solve the core once, and ascend through
# the inner columns. Transposing exchanges b with c, v with w, and δ with δ*.
function _border_sweep(E::_BorderElimination{L,T,R}, M, rhs, tr, solver) where {L,T,R}
    n = size(E.core, 1)
    m = length(rhs) - n
    A = tr ? Base.transpose(M) : M
    V, W = tr ? (E.W, E.V) : (E.V, E.W)
    δ, δstar = tr ? (E.δstar, E.δ) : (E.δ, E.δstar)
    z = Vector{T}(rhs)
    g₁ = Vector{R}(undef, m)
    for i in m:-1:1
        k = n + i
        f = view(z, 1:k-1)
        g = z[k]
        if solver isa BECBordered
            g₁[i] = R(g)
            z[k] = zero(T)
        else
            # BED steps 3–4, or BEM steps 5–7. Round each unknown to
            # solution precision before applying it to another equation.
            w = view(W, 1:k-1, i)
            y₁ = T((R(g) - _border_dot(R, w, f)) / δstar[i])
            z[k] = y₁
            for j in eachindex(f)
                f[j] -= A[j,k] * y₁
            end
            g₁[i] = R(g) - R(A[k,k]) * R(y₁)
        end
    end
    # BEM step 8 is the only inner solve.
    core = tr ? Base.transpose(E.core) : E.core
    z[1:n] = core \ view(z, 1:n)
    solver isa BEDBordered && return z
    for i in 1:m
        k = n + i
        ξ = view(z, 1:k-1)
        c = view(A, k, 1:k-1)
        # BEC steps 4–5, or BEM steps 9–11.
        y₂ = T((g₁[i] - _border_dot(R, c, ξ)) / δ[i])
        for j in eachindex(ξ)
            ξ[j] -= V[j,i] * y₂
        end
        z[k] += y₂
    end
    return z
end

function _border_eliminate(M::Matrix{T}, n, core, solver) where {T}
    issuccess(core) && all(isfinite, core.factors) || return nothing
    R = accumulator_precision(T)
    N = size(M, 1)
    m = N - n
    E = _BorderElimination(core, zeros(T, N-1, m), zeros(T, N-1, m),
                           zeros(R, m), zeros(R, m))
    for i in 1:m
        k = n + i
        b, c, d = view(M, 1:k-1, k), view(M, k, 1:k-1), M[k,k]
        # BEM steps 1–4. Each sweep here reads only the preceding columns.
        w = _border_sweep(E, M, c, true, solver)
        δstar, left = _border_denominator(R, d, b, w)
        v = _border_sweep(E, M, b, false, solver)
        δ, right = _border_denominator(R, d, c, v)
        if !isfinite(δstar) || !isfinite(δ) || iszero(δstar) || iszero(δ)
            return nothing
        end
        if solver isa BEMBordered
            tol = R(8k) * R(unit_roundoff(T))
            (abs(δstar) <= tol * left || abs(δ) <= tol * right) && return nothing
        end
        E.W[1:k-1,i] = w
        E.V[1:k-1,i] = v
        E.δstar[i], E.δ[i] = δstar, δ
    end
    return E
end

function _border_direct(M, A, core)
    if !_border_weak_pivot(core, A)
        L = lu(M; check = false)
        !_border_weak_pivot(L, M) && return L, :direct
    end
    return _border_svd(M), :svd
end

function _border_factor(M::Matrix{T}, n, scalar, solver::AbstractBorderedSolver) where {T}
    R = accumulator_precision(T)
    wide = T === R ? M : Matrix{R}(M)
    α, αt = opnorm(wide, Inf), opnorm(wide, 1)
    if solver isa KrylovBordered
        return BorderedFactorization(M, n, scalar, solver, nothing, α, αt, :gmres, false)
    end
    A = view(M, 1:n, 1:n)
    core = lu(A; check = false)
    if solver isa DirectBordered
        factors, method = _border_direct(M, A, core)
        fallback = method === :svd
    else
        method = solver isa BEDBordered ? :bed : solver isa BECBordered ? :bec :
                 size(M, 1) == n + 1 ? :bem : :bemw
        factors = _border_eliminate(M, n, core, solver)
        fallback = isnothing(factors) && solver isa BEMBordered && solver.fallback
        if fallback
            factors, method = _border_direct(M, A, core)
        end
    end
    return BorderedFactorization(M, n, scalar, solver, factors, α, αt, method, fallback)
end

"""
    factorize_bordered(A, B, C, D0; solver = BEMBordered())

Prepare a reusable copy of `[A B; Cᵀ D₀]` and the data for both orientations.
For one border use vectors and a scalar corner. Otherwise use two matrices
of size `n × m` and a square corner of width `m ⩾ 1`. The leading systems
in BEMW must permit stable solves. See [Govaerts (2000)](@cite:Govaerts2000),
pp. 65–66, §3.6.3. A Krylov cache retains the matrix for its action.
Incompatible shapes raise `DimensionMismatch` and nonfinite data raise
`ArgumentError`.

```jldoctest
julia> using WaveContinuation

julia> F = factorize_bordered(ones(1,1), [2.0], [1.0], 0.0);

julia> a = bordered_solve(F, [5.0], 1.0);

julia> b = bordered_solve(F, [3.0], 2.0; transpose = true);

julia> (a.y, b.y)
(2.0, 2.0)
```
"""
function factorize_bordered(A::AbstractMatrix, B, C, D0; solver = BEMBordered())
    T = _border_type(A, B, C, D0)
    M, n, scalar = _border_matrix(T, A, B, C, D0)
    return _border_factor(M, n, scalar, solver)
end

function _border_linear(F::BorderedFactorization{T}, b, tr) where {T}
    data = F.factors
    isnothing(data) && return zeros(T, length(b))
    if data isa _BorderElimination
        return _border_sweep(data, F.matrix, b, tr, F.solver)
    elseif data isa _BorderSVD
        return Vector{T}(_border_pinv(data, b, tr))
    end
    return (tr ? Base.transpose(data) : data) \ Vector{T}(b)
end

function _border_solve_cached(F::BorderedFactorization{T,R}, b, tr) where {T,R}
    A = tr ? Base.transpose(F.matrix) : F.matrix
    a = tr ? F.norm_transpose : F.norm_forward
    solver = F.solver
    if solver isa KrylovBordered
        return _border_gmres(v -> _border_apply(A, v), b, F.n, F.scalar, solver, a, tr)
    end
    data = F.factors
    valid = !isnothing(data) && (!(data isa _BorderSVD) || data.rank == length(b))
    z = _border_linear(F, b, tr)
    rhs, u = Vector{R}(b), Vector{R}(z)
    r = rhs - _border_apply(A, u)
    err = _border_errors(r, u, rhs, F.n, a)
    iterations = isnothing(data) ? 0 : 1
    if solver isa BEMBordered && valid && isfinite(err.backward_error)
        for _ in 1:solver.refine
            iszero(err.backward_error) && break
            correction = _border_linear(F, r, tr)
            trial = Vector{T}(u + Vector{R}(correction))
            v = Vector{R}(trial)
            residual = rhs - _border_apply(A, v)
            improved = _border_errors(residual, v, rhs, F.n, a)
            improved.backward_error < err.backward_error || break
            z, u, r, err = trial, v, residual, improved
            iterations += 1
        end
    end
    tol = R(32 * length(b)) * R(unit_roundoff(T))
    ok = valid && isfinite(err.backward_error) &&
         (!solver.check_residual || err.backward_error <= tol)
    if !ok && solver isa BEMBordered && solver.fallback && !F.used_fallback
        direct = DirectBordered(check_residual = solver.check_residual)
        backup = _border_factor(F.matrix, F.n, F.scalar, direct)
        result = _border_solve_cached(backup, b, tr)
        return BorderedSolveResult(result.x, result.y, result.residual_x, result.residual_y,
                                   result.backward_error, result.converged,
                                   iterations + result.iterations, result.method, true)
    end
    return _border_result(z, F.n, F.scalar, err, ok, iterations, F.method, F.used_fallback)
end

"""
    bordered_solve(A, B, C, D0, f, g; solver = BEMBordered(), transpose = false)
    bordered_solve(F::BorderedFactorization, f, g; transpose = false)
    bordered_solve(op, f, g; solver = KrylovBordered(), op_norm_est = nothing,
                   transpose = false, transpose_op = nothing)

Return a [`BorderedSolveResult`](@ref) for `[A B; Cᵀ D₀] (x,y) = (f,g)` or
its transpose. Use vectors `B,C` and numbers `D0,g` for scalar `y`. Matrix
borders and a vector `g` preserve a vector `y` even at width one. Provide
finite real data in consistent units. The direct and elimination checks
use a backward error threshold of `32(n+m)` units of solution roundoff.
See [Govaerts (2000)](@cite:Govaerts2000), pp. 61–66.

For a matrix-free solve supply `op(v,y)` returning the two blocks of the
matrix product. The input `g` selects scalar or vector border arguments.
Provide `transpose_op` when asking for the transpose. A supplied infinity
norm estimate is used only for the backward error. Otherwise the largest
observed ratio of output to input infinity norms estimates that norm.
Convergence always uses the two original equations, as in
[Dijkstra et al. (2014)](@cite:ADijkstra2014), pp. 11–12.

```jldoctest
julia> using WaveContinuation

julia> F = factorize_bordered(ones(1,1), [1.0], [1.0], 0.0);

julia> r = bordered_solve(F, [5.0], 2.0);

julia> (r.x, r.y, r.converged)
([2.0], 3.0, true)
```
"""
function bordered_solve(A::AbstractMatrix, B, C, D0, f, g;
                        solver = BEMBordered(), transpose::Bool = false)
    T = _border_type(A, B, C, D0, f, g)
    M, n, scalar = _border_matrix(T, A, B, C, D0)
    b = _border_pack(T, f, g, n, size(M, 1) - n, scalar)
    return _border_solve_cached(_border_factor(M, n, scalar, solver), b, transpose)
end

function bordered_solve(F::BorderedFactorization{T}, f::AbstractVector, g; transpose::Bool = false) where {T}
    _border_type(F.matrix, f, g) === T ||
        throw(ArgumentError("Rebuild the factorization in the precision of the right-hand side."))
    b = _border_pack(T, f, g, F.n, size(F.matrix, 1) - F.n, F.scalar)
    return _border_solve_cached(F, b, transpose)
end

"""
    singular_core_solve(A, B, C, D0, f, g)

Solve with a core of numerical rank `n−1`. For a single border the left
null vector determines `y`, and the last row fixes the free component of
`x` along the right null vector. The two nonzero pairings required by
[Keller (1986)](@cite:Keller1986), pp. 68–70, Eqs. (4.15)–(4.17), are
precisely the ABCD conditions in [Cliffe et al. (2000)](@cite:Cliffe2000),
p. 51, Lemma 3.1. With more borders solve the projected equations for
all border variables and one null coefficient. A different core rank
raises `ArgumentError`. A singular reduced system triggers a full solve
with rank diagnostics.

```jldoctest
julia> using WaveContinuation

julia> r = singular_core_solve(zeros(1,1), [2.0], [1.0], 0.0, [4.0], 3.0);

julia> (r.x, r.y, r.converged)
([3.0], 2.0, true)
```
"""
function singular_core_solve(A::AbstractMatrix, B, C, D0, f, g)
    T = _border_type(A, B, C, D0, f, g)
    R = accumulator_precision(T)
    M, n, scalar = _border_matrix(T, A, B, C, D0)
    m = size(M, 1) - n
    b = _border_pack(T, f, g, n, m, scalar)
    K = view(M, 1:n, 1:n)
    F = _border_svd(K)
    F.rank == n - 1 || throw(ArgumentError("Expected a core with numerical nullity one."))
    φ = F.V[:,end]
    # A zero singular value leaves no column to normalize in a one-sided
    # SVD. The right null direction of the transpose is always available.
    ψ = R === Float64 || R === Float32 ? F.U[:,end] : _border_svd(Base.transpose(K)).V[:,end]
    W = Matrix{R}(M)
    U, L, D = W[1:n,n+1:end], W[n+1:end,1:n], W[n+1:end,n+1:end]
    rhs = Vector{R}(b)
    f₀, g₀ = rhs[1:n], rhs[n+1:end]
    if m == 1
        # Keller's order avoids subtracting two separately amplified solutions.
        col, row = view(U, :, 1), view(L, 1, :)
        left, right = dot(ψ, col), dot(row, φ)
        tol = R(n) * R(unit_roundoff(T))
        if abs(left) <= tol * norm(col) || abs(right) <= tol * norm(row)
            return _border_solve_cached(_border_factor(M, n, scalar, DirectBordered()), b, false)
        end
        y = dot(ψ, f₀) / left
        x₀ = _border_pinv(F, f₀ - col*y)
        α = (g₀[1] - D[1,1]*y - dot(row, x₀)) / right
        z = Vector{T}(vcat(x₀ + φ*α, y))
    else
        # Write x = A⁺(f−By) + φα. The first row enforces compatibility
        # with range(A), the last m rows are the original constraints.
        x₀ = _border_pinv(F, f₀)
        X = Matrix{R}(undef, n, m)
        for j in 1:m
            X[:,j] = _border_pinv(F, view(U, :, j))
        end
        H = [Base.transpose(ψ)*U zero(R); D-L*X L*φ]
        small = lu(H; check = false)
        if _border_weak_pivot(small, H)
            return _border_solve_cached(_border_factor(M, n, scalar, DirectBordered()), b, false)
        end
        q = small \ vcat(dot(ψ, f₀), g₀ - L*x₀)
        y = q[1:m]
        z = Vector{T}(vcat(x₀ - X*y + φ*q[end], y))
    end
    u = Vector{R}(z)
    e = _border_errors(rhs - W*u, u, rhs, n, opnorm(W, Inf))
    ok = e.backward_error <= R(32 * length(b)) * R(unit_roundoff(T))
    return _border_result(z, n, scalar, e, ok, 1, :singular_core, false)
end

"""
    TwoLevelBorderedPreconditioner(A, B, C, D0, split)
    TwoLevelBorderedPreconditioner(A, B, C, D0; split)
    TwoLevelBorderedPreconditioner(J11, J12, J21, J22, B, C, D0)

Eliminate the first `split` state coordinates and retain every border
in the reduced system. For the partition `[J₁₁ U; L H]` the second
factor is the pivoted LU of `H − L J₁₁⁻¹ U`, including its corner.
See [Dijkstra et al. (2014)](@cite:ADijkstra2014), pp. 16–17,
Eqs. (3.24)–(3.26). Both levels must be nonsingular. Supply an
approximation of the blocks for an approximate right preconditioner.

Apply the inverse with `P(v,y)` or `P(v,y; transpose = true)`. The
Krylov solver chooses the orientation automatically for this type.

```jldoctest
julia> using WaveContinuation

julia> P = TwoLevelBorderedPreconditioner([2.0 0; 0 0], [0.0,1.0], [0.0,1.0], 0.0, 1);

julia> P([4.0,3.0], 5.0)
([2.0, 5.0], 3.0)
```
"""
struct TwoLevelBorderedPreconditioner{R,F}
    n::Int
    m::Int
    split::Int
    first::F
    last::F
    lower::Matrix{R}
    upper_solved::Matrix{R}
end

function TwoLevelBorderedPreconditioner(A::AbstractMatrix, B, C, D0, split::Integer)
    R = accumulator_precision(_border_type(A, B, C, D0))
    M, n, _ = _border_matrix(R, A, B, C, D0)
    !(split isa Bool) && 1 <= split < n ||
        throw(ArgumentError("Choose a split strictly inside the core."))
    k = Int(split)
    first = lu(M[1:k,1:k]; check = false)
    issuccess(first) || throw(ArgumentError("The leading block must be invertible."))
    U = first \ M[1:k,k+1:end]
    L = M[k+1:end,1:k]
    H = _border_finite(M[k+1:end,k+1:end] - L*U)
    last = lu(H; check = false)
    issuccess(last) || throw(ArgumentError("The reduced bordered block must be invertible."))
    return TwoLevelBorderedPreconditioner(n, size(M, 1) - n, k, first, last, L, U)
end

TwoLevelBorderedPreconditioner(A, B, C, D0; split) =
    TwoLevelBorderedPreconditioner(A, B, C, D0, split)

function TwoLevelBorderedPreconditioner(J11, J12, J21, J22, B, C, D0)
    size(J11, 1) == size(J11, 2) && size(J22, 1) == size(J22, 2) ||
        throw(DimensionMismatch("Both diagonal blocks must be square."))
    return TwoLevelBorderedPreconditioner([J11 J12; J21 J22], B, C, D0, size(J11, 1))
end

Base.show(io::IO, P::TwoLevelBorderedPreconditioner) =
    print(io, "TwoLevelBorderedPreconditioner(n=", P.n, ", m=", P.m, ", split=", P.split, ")")

function _border_two_level(P::TwoLevelBorderedPreconditioner{R}, b, tr) where {R}
    length(b) == P.n + P.m || throw(DimensionMismatch("Wrong preconditioner size."))
    f, g = Vector{R}(b[1:P.split]), Vector{R}(b[P.split+1:end])
    if tr
        y = Base.transpose(P.last) \ (g - Base.transpose(P.upper_solved)*f)
        x = Base.transpose(P.first) \ (f - Base.transpose(P.lower)*y)
    else
        z = P.first \ f
        y = P.last \ (g - P.lower*z)
        x = z - P.upper_solved*y
    end
    return vcat(x, y)
end

function (P::TwoLevelBorderedPreconditioner)(v::AbstractVector, y; transpose::Bool = false)
    T = _border_type(v, y)
    y isa Number && P.m != 1 && throw(DimensionMismatch("Expected a vector border."))
    b = _border_pack(T, v, y, P.n, P.m, y isa Number)
    z = _border_finite(Vector{T}(_border_two_level(P, b, transpose)))
    return _border_pair(z, P.n, y isa Number)
end

function _border_action(op, z, n, scalar, ::Type{T}, ::Type{R}) where {T,R}
    v, y = _border_pair(Vector{T}(z), n, scalar)
    pair = op(v, y)
    pair isa Tuple && length(pair) == 2 ||
        throw(ArgumentError("An operator must return a pair of state and border values."))
    return _border_pack(R, pair[1], pair[2], n, length(z) - n, scalar)
end

function _border_preconditioner(P, n, m, scalar, tr, ::Type{T}, ::Type{R}) where {T,R}
    isnothing(P) && return identity
    if P isa TwoLevelBorderedPreconditioner
        (P.n, P.m) == (n, m) || throw(DimensionMismatch("Wrong preconditioner block sizes."))
        return z -> _border_finite(Vector{R}(_border_two_level(P, z, tr)))
    elseif P isa AbstractMatrix
        size(P) == (n+m, n+m) || throw(DimensionMismatch("Wrong preconditioner size."))
        F = lu(_border_finite(Matrix{R}(P)); check = false)
        issuccess(F) || throw(ArgumentError("The preconditioner must be invertible."))
        L = tr ? Base.transpose(F) : F
        return z -> _border_finite(L \ z)
    end
    if applicable(P, zeros(T, n), scalar ? zero(T) : zeros(T, m))
        return z -> _border_action(P, z, n, scalar, T, R)
    end
    return function (z)
        v = Vector{T}(z)
        w = applicable(P, v) ? P(v) : (tr ? Base.transpose(P) : P) \ v
        w isa AbstractVector && length(w) == n + m ||
            throw(DimensionMismatch("An inverse action must preserve vector length."))
        return _border_finite(Vector{R}(w))
    end
end

# Saad and Schultz (1986), pp. 860–862. Each column is orthogonalized
# before applying the old rotations and constructing its own final rotation.
function _border_arnoldi!(V, H, w, j, twice)
    h = view(H, 1:j+1, j)
    fill!(h, zero(eltype(H)))
    for _ in 1:(twice ? 2 : 1)
        for i in 1:j
            v = view(V, :, i)
            a = dot(v, w)
            h[i] += a
            w .-= a .* v
        end
    end
    h[j+1] = norm(w)
    return h[j+1]
end

function _border_givens!(H, cs, sn, g, j)
    for i in 1:j-1
        a, b = H[i,j], H[i+1,j]
        H[i,j] = cs[i]*a + sn[i]*b
        H[i+1,j] = cs[i]*b - sn[i]*a
    end
    a, b = H[j,j], H[j+1,j]
    h = hypot(a, b)
    isfinite(h) && !iszero(h) || return false
    cs[j], sn[j] = a/h, b/h
    H[j,j], H[j+1,j] = h, zero(h)
    g[j+1], g[j] = -sn[j]*g[j], cs[j]*g[j]
    return true
end

function _border_gmres(action, b::Vector{T}, n, scalar, solver, op_norm_est, tr) where {T}
    R = accumulator_precision(T)
    N = length(b)
    k = min(N, solver.restart, solver.maxiter)
    estimate = isnothing(op_norm_est)
    a = estimate ? zero(R) : _border_norm_est(R, op_norm_est)
    apply_inverse = _border_preconditioner(solver.preconditioner, n, N-n, scalar, tr, T, R)
    rtol = isnothing(solver.rtol) ? R(32)*R(unit_roundoff(T)) : R(solver.rtol)
    atol = isnothing(solver.atol) ? zero(R) : R(solver.atol)
    isfinite(atol) || throw(ArgumentError("The absolute tolerance overflows the accumulator."))
    rhs = Vector{R}(b)
    target = max(atol, rtol * norm(rhs))
    z = zeros(T, N)
    u = zeros(R, N)
    r = copy(rhs)
    β = norm(r)
    iterations = 0
    V = Matrix{R}(undef, N, k+1)
    Z = Matrix{R}(undef, N, k)
    H = zeros(R, k+1, k)
    cs, sn, g = zeros(R, k), zeros(R, k), zeros(R, k+1)
    while β > target && iterations < solver.maxiter
        fill!(g, zero(R))
        g[1] = β
        V[:,1] .= r ./ β
        steps = 0
        breakdown = false
        for j in 1:min(k, solver.maxiter - iterations)
            iterations += 1
            zj = view(Z, :, j)
            zj .= apply_inverse(view(V, :, j))
            w = action(zj)
            if estimate && !iszero(norm(zj, Inf))
                a = max(a, norm(w, Inf) / norm(zj, Inf))
            end
            initial = norm(w)
            h = _border_arnoldi!(V, H, w, j, solver.reorthogonalize)
            breakdown = h <= R(N) * R(unit_roundoff(T)) * initial
            if !_border_givens!(H, cs, sn, g, j)
                breakdown = true
                break
            end
            steps = j
            (breakdown || abs(g[j+1]) <= target) && break
            V[:,j+1] .= w ./ h
        end
        iszero(steps) && break
        idx = 1:steps
        coeff = UpperTriangular(view(H, idx, idx)) \ view(g, idx)
        mul!(u, view(Z, :, idx), coeff, one(R), one(R))
        # Verify the actual rounded answer, independent of the projected
        # least-squares residual and of the preconditioner.
        z .= u
        u .= z
        product = action(u)
        if estimate && !iszero(norm(u, Inf))
            a = max(a, norm(product, Inf) / norm(u, Inf))
        end
        r .= rhs .- product
        β = norm(r)
        breakdown && break
    end
    err = _border_errors(r, u, rhs, n, a)
    ok = isfinite(β) && β <= target && isfinite(err.backward_error)
    return _border_result(z, n, scalar, err, ok, iterations, :gmres, false)
end

function bordered_solve(op, f::AbstractVector, g; solver = KrylovBordered(),
                        op_norm_est = nothing, transpose::Bool = false, transpose_op = nothing)
    solver isa KrylovBordered || throw(ArgumentError("An operator requires KrylovBordered."))
    transpose && isnothing(transpose_op) &&
        throw(ArgumentError("Supply transpose_op for the matrix-free transpose solve."))
    act = transpose ? transpose_op : op
    T = _border_type(f, g)
    R = accumulator_precision(T)
    n, m, scalar = length(f), length(g), g isa Number
    n > 0 && m > 0 || throw(DimensionMismatch("Both blocks must be nonempty."))
    b = _border_pack(T, f, g, n, m, scalar)
    apply = z -> _border_action(act, z, n, scalar, T, R)
    return _border_gmres(apply, b, n, scalar, solver, op_norm_est, transpose)
end
