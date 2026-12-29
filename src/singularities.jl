# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)

# Generic-precision rank & nullspace utilities, simple fold (LP) location
# (Govaerts 2000 Ch. 4: minimal bordered and Moore–Spence), simple branch point
# (BP) location (Govaerts 2000 §7.8.4 Eq. 7.132), projected Hessian null-cone
# direction solver (Allgower & Georg 2003 Ch. 8; Keller 1986 Ch. 5), and
# algebraic / transverse / desingularized branch switching.

# ---------------------------------------------------------------------------
# Generic-precision linear-algebra helpers (Float32, Float64, Double64, BigFloat)
# ---------------------------------------------------------------------------

# Pure-Julia one-sided Jacobi SVD for small/moderate generic-precision matrices
# when LinearAlgebra.svd is unavailable (Double64, BigFloat).
function _generic_svd(M::AbstractMatrix{T}) where {T<:AbstractFloat}
    if T <: Union{Float32, Float64}
        F = svd(Matrix{T}(M); full = true)
        return (U = F.U, S = F.S, Vt = F.Vt)
    end
    m, n = size(M)
    transposed = m < n
    A = transposed ? Matrix{T}(transpose(M)) : Matrix{T}(M)
    p, q = size(A)  # p >= q
    U = copy(A)
    V = Matrix{T}(I, q, q)
    tol = T(8) * eps(T)
    max_sweeps = 60
    for _ in 1:max_sweeps
        converged = true
        for i in 1:(q - 1), j in (i + 1):q
            a = zero(T)
            b = zero(T)
            c = zero(T)
            @inbounds for r in 1:p
                ui = U[r, i]
                uj = U[r, j]
                a += ui * ui
                b += uj * uj
                c += ui * uj
            end
            if abs(c) <= tol * sqrt(a * b)
                continue
            end
            converged = false
            ζ = (b - a) / (T(2) * c)
            t = (ζ >= zero(T) ? one(T) : -one(T)) / (abs(ζ) + hypot(one(T), ζ))
            cs = inv(hypot(one(T), t))
            sn = cs * t
            @inbounds for r in 1:p
                ui = U[r, i]
                uj = U[r, j]
                U[r, i] = cs * ui - sn * uj
                U[r, j] = sn * ui + cs * uj
            end
            @inbounds for r in 1:q
                vi = V[r, i]
                vj = V[r, j]
                V[r, i] = cs * vi - sn * vj
                V[r, j] = sn * vi + cs * vj
            end
        end
        converged && break
    end
    S = Vector{T}(undef, q)
    for j in 1:q
        nj = norm(view(U, :, j))
        S[j] = nj
        if nj > zero(T)
            U[:, j] ./= nj
        end
    end
    perm = sortperm(S; rev = true)
    S = S[perm]
    U_thin = U[:, perm]
    V_ord = V[:, perm]
    # Complete U to full orthogonal p × p matrix via Gram-Schmidt when p > q or zero singular values.
    U_full = Matrix{T}(undef, p, p)
    filled = 0
    for j in 1:q
        v = copy(U_thin[:, j])
        for k in 1:filled
            v .-= dot(view(U_full, :, k), v) .* view(U_full, :, k)
        end
        nv = norm(v)
        if nv > T(100) * eps(T)
            filled += 1
            U_full[:, filled] .= v ./ nv
        end
    end
    for eidx in 1:p
        filled == p && break
        v = zeros(T, p)
        v[eidx] = one(T)
        for _ in 1:2
            for k in 1:filled
                v .-= dot(view(U_full, :, k), v) .* view(U_full, :, k)
            end
        end
        nv = norm(v)
        if nv > T(100) * eps(T)
            filled += 1
            U_full[:, filled] .= v ./ nv
        end
    end
    Vt_full = Matrix{T}(transpose(V_ord))
    if transposed
        return (U = V_ord, S = S, Vt = Matrix{T}(transpose(U_full)))
    end
    return (U = U_full, S = S, Vt = Vt_full)
end

# Estimate numerical rank from singular values using Golub–Van Loan tolerance,
# optionally scaled against an ambient operator norm (crucial when n = 1 and A ≈ 0).
function _numerical_rank(S::AbstractVector{T}, m::Int, n::Int;
                         rtol = nothing, scale::Real = zero(T)) where {T<:AbstractFloat}
    isempty(S) && return 0
    smax = max(S[1], T(scale))
    iszero(smax) && return 0
    tol = isnothing(rtol) ? max(T(m), T(n)) * sqrt(eps(T)) * smax : T(rtol) * smax
    return count(s -> s > tol, S)
end

# Exact closed-form real symmetric 2×2 eigendecomposition in arbitrary floating precision,
# equilibrated and using λ_small = det / λ_big so extreme anisotropy (e.g. 10^10 vs 10^-10)
# never loses the small eigenvalue to cancellation.
function _sym_eigen_2x2(a11::T, a12::T, a22::T) where {T<:AbstractFloat}
    sc = max(abs(a11), abs(a12), abs(a22))
    if iszero(sc) || !isfinite(sc)
        return (zero(T), zero(T), T[one(T), zero(T)], T[zero(T), one(T)])
    end
    b11 = a11 / sc
    b12 = a12 / sc
    b22 = a22 / sc
    tr_half = (b11 + b22) / T(2)
    diff_half = (b11 - b22) / T(2)
    rad = hypot(diff_half, b12)
    μ_big = tr_half >= zero(T) ? (tr_half + rad) : (tr_half - rad)
    det_b = b11 * b22 - b12 * b12
    μ_small = iszero(μ_big) ? zero(T) : (det_b / μ_big)
    μ1, μ2 = μ_big >= μ_small ? (μ_big, μ_small) : (μ_small, μ_big)
    λ1 = μ1 * sc
    λ2 = μ2 * sc
    if iszero(b12) && iszero(diff_half)
        return (λ1, λ2, T[one(T), zero(T)], T[zero(T), one(T)])
    end
    # Null vector of B - μ1 I from whichever row has larger norm.
    r1a, r1b = b11 - μ1, b12
    r2a, r2b = b12, b22 - μ1
    n_row1 = hypot(r1a, r1b)
    n_row2 = hypot(r2a, r2b)
    v1 = n_row1 >= n_row2 ? T[-r1b, r1a] : T[r2b, -r2a]
    n1 = norm(v1)
    e1 = iszero(n1) ? T[one(T), zero(T)] : v1 ./ n1
    e2 = T[-e1[2], e1[1]]
    return (λ1, λ2, e1, e2)
end

# Sign of det(M) computed without overflow from pivoted LU (returns +1, -1, or 0).
function _lu_det_sign(M::AbstractMatrix{T}) where {T<:AbstractFloat}
    F = lu(Matrix{T}(M); check = false)
    issuccess(F) || return 0
    # Count transpositions from row permutation ipiv.
    swaps = 0
    @inbounds for i in eachindex(F.ipiv)
        if F.ipiv[i] != i
            swaps += 1
        end
    end
    s = iseven(swaps) ? 1 : -1
    U = F.U
    @inbounds for i in 1:size(U, 1)
        d = U[i, i]
        (iszero(d) || !isfinite(d)) && return 0
        if d < zero(T)
            s = -s
        end
    end
    return s
end

# ---------------------------------------------------------------------------
# Simple fold (LP) location: minimal bordered & Moore–Spence
# ---------------------------------------------------------------------------

"""
    locate_fold(prob::ZeroProblem, u_init, p_init;
                method = :minimal_bordered, tol = nothing, maxiter = 25,
                bracket = (0, 0), label = :LP, linear_solver = BEMBordered())

Refine a simple quadratic fold (limit point, `LP`) of `prob` from an initial
guess `(u_init, p_init)` and verify the nondegeneracy conditions of
[Govaerts (2000)](@cite:Govaerts2000), Chapter 4, pp. 71–74, Propositions
4.1.1 and 4.1.2, and [Cliffe, Spence and Tavener (2000)](@cite:Cliffe2000),
pp. 51–52, Theorem 3.1:

```text
rank(A) = n − 1,   rank([A  b]) = n,   A φ = 0,   Aᵀ ψ = 0,
ψᵀ b ≠ 0,   ψᵀ F_xx[φ, φ] ≠ 0,   p″ = −(ψᵀ F_xx[φ, φ]) / (ψᵀ b).
```

Choose `method = :minimal_bordered` (default, solving the `(n + 1)`-dimensional
system `(F, H) = 0` where `H = det(A) / det(M_A)` from
[Govaerts (2000)](@cite:Govaerts2000), Eqs. 4.12–4.19) or
`method = :moore_spence` (solving the `(2n + 1)`-dimensional system
`(F, A v, cᵀ v − 1) = 0` from [Govaerts (2000)](@cite:Govaerts2000),
Eqs. 4.5–4.7). Returns a [`SpecialPoint`](@ref) whose `diagnostics` field
records `rank_A`, `rank_D`, `psi_b`, `psi_Fxx`, `curvature`, `is_quadratic_fold`,
`phi`, and `psi`.

```jldoctest
julia> using WaveContinuation

julia> prob = ZeroProblem((u, p) -> [u[1]^2 - p]);

julia> lp = locate_fold(prob, [0.1], 0.01);

julia> lp.converged && abs(lp.point.parameter) < 1e-12 && isapprox(lp.diagnostics.curvature, 2.0; atol = 1e-6)
true
```
"""
function locate_fold(prob::ZeroProblem, u_init::AbstractVector, p_init::Real;
                     method::Symbol = :minimal_bordered, tol = nothing,
                     maxiter::Integer = 25, bracket::Tuple{Int, Int} = (0, 0),
                     label::Symbol = :LP,
                     linear_solver::AbstractBorderedSolver = BEMBordered())
    method in (:minimal_bordered, :moore_spence) ||
        throw(ArgumentError(lazy"Got method = :$method. Choose :minimal_bordered or :moore_spence."))
    _check_positive_int("maxiter", maxiter)
    if !isnothing(tol)
        _check_positive_weight("tol", tol)
    end
    T = float(promote_type(eltype(u_init), typeof(p_init)))
    x = collect(T, u_init)
    p = T(p_init)
    all(isfinite, x) && isfinite(p) ||
        throw(ArgumentError("Initial guess (u_init, p_init) must be finite."))
    n = length(x)
    tol_eff = isnothing(tol) ? max(T(64) * eps(T), eps(T)^(T(3) / T(4))) : T(tol)

    A0, b0_col = evaluate_jacobian(prob, x, p)
    size(A0) == (n, n) ||
        throw(DimensionMismatch(lazy"locate_fold requires a square state Jacobian A ∈ ℝ^(n×n), got $(size(A0))."))
    sv0 = _generic_svd(A0)
    φ_init = copy(sv0.Vt[n, :])
    ψ_init = copy(sv0.U[:, n])

    converged = false
    iters = 0
    final_res = T(Inf)

    if method === :minimal_bordered
        # Fixed border vectors b_bor ≈ ψ_init, c_bor ≈ φ_init keep M_A = [A b_bor; c_bor' 0] nonsingular.
        b_bor = copy(ψ_init)
        c_bor = copy(φ_init)
        d_bor = zero(T)
        for iter in 1:maxiter
            iters = iter
            F = Vector{T}(evaluate_residual(prob, x, p))
            A, b = evaluate_jacobian(prob, x, p)
            # Solve M_A [v; H] = [0; 1] and M_A^T [w; H] = [0; 1] via DirectBordered (safe at singular A).
            sol_v = bordered_solve(A, b_bor, c_bor, d_bor, zeros(T, n), one(T); solver = DirectBordered())
            sol_w = bordered_solve(A, b_bor, c_bor, d_bor, zeros(T, n), one(T); solver = DirectBordered(), transpose = true)
            v_vec = sol_v.x
            H_val = sol_v.y
            w_vec = sol_w.x

            final_res = max(norm(F, Inf), abs(H_val))
            if final_res <= tol_eff
                converged = true
                break
            end

            # H_z q = -wᵀ (A_z q) v = -wᵀ D²F(x, p)[(v, 0), q].
            Hu = Vector{T}(undef, n)
            e = zeros(T, n)
            for j in 1:n
                e[j] = one(T)
                d2 = evaluate_second_derivative(prob, x, p, v_vec, zero(T), e, zero(T))
                Hu[j] = -T(dot(w_vec, d2))
                e[j] = zero(T)
            end
            d2p = evaluate_second_derivative(prob, x, p, v_vec, zero(T), zeros(T, n), one(T))
            Hp = -T(dot(w_vec, d2p))

            sol_step = bordered_solve(A, b, Hu, Hp, -F, -H_val; solver = DirectBordered())
            dx, dp = sol_step.x, sol_step.y
            if !all(isfinite, dx) || !isfinite(dp)
                break
            end
            x .+= dx
            p += dp
            if max(norm(dx, Inf), abs(dp)) <= tol_eff &&
               max(norm(evaluate_residual(prob, x, p), Inf), abs(H_val)) <= T(10) * tol_eff
                F_chk = Vector{T}(evaluate_residual(prob, x, p))
                A_chk, _ = evaluate_jacobian(prob, x, p)
                H_chk = bordered_solve(A_chk, b_bor, c_bor, d_bor, zeros(T, n), one(T); solver = DirectBordered()).y
                final_res = max(norm(F_chk, Inf), abs(H_chk))
                if final_res <= tol_eff
                    converged = true
                    break
                end
            end
        end
    else
        # Moore–Spence (2n + 1)-system: (F(x, p), A(x, p) v, cᵀ v - 1) = 0 (Govaerts 2000 Prop. 4.1.1).
        c_vec = copy(φ_init)
        v_vec = copy(φ_init)
        v_vec ./= dot(c_vec, v_vec)
        for iter in 1:maxiter
            iters = iter
            F = Vector{T}(evaluate_residual(prob, x, p))
            A, b = evaluate_jacobian(prob, x, p)
            Av = A * v_vec
            norm_res = dot(c_vec, v_vec) - one(T)
            final_res = max(norm(F, Inf), norm(Av, Inf), abs(norm_res))
            if final_res <= tol_eff
                converged = true
                break
            end

            # Assemble (2n + 1) × (2n + 1) Moore–Spence Jacobian.
            J_ms = zeros(T, 2n + 1, 2n + 1)
            J_ms[1:n, 1:n] .= A
            J_ms[1:n, n + 1] .= b
            # Row block 2: ∂_x(A v) δx + ∂_p(A v) δp + A δv.
            e = zeros(T, n)
            for j in 1:n
                e[j] = one(T)
                J_ms[(n + 1):(2n), j] .= evaluate_second_derivative(prob, x, p, e, zero(T), v_vec, zero(T))
                e[j] = zero(T)
            end
            J_ms[(n + 1):(2n), n + 1] .= evaluate_second_derivative(prob, x, p, zeros(T, n), one(T), v_vec, zero(T))
            J_ms[(n + 1):(2n), (n + 2):(2n + 1)] .= A
            J_ms[2n + 1, (n + 2):(2n + 1)] .= c_vec

            rhs = vcat(-F, -Av, -norm_res)
            fac = lu(J_ms; check = false)
            issuccess(fac) || break
            Δ = fac \ rhs
            all(isfinite, Δ) || break
            x .+= view(Δ, 1:n)
            p += Δ[n + 1]
            v_vec .+= view(Δ, (n + 2):(2n + 1))
            if norm(Δ, Inf) <= tol_eff
                F_chk = Vector{T}(evaluate_residual(prob, x, p))
                A_chk, _ = evaluate_jacobian(prob, x, p)
                final_res = max(norm(F_chk, Inf), norm(A_chk * v_vec, Inf), abs(dot(c_vec, v_vec) - one(T)))
                if final_res <= tol_eff
                    converged = true
                    break
                end
            end
        end
    end

    # Post-convergence rank and quadratic nondegeneracy verification.
    F_fin = Vector{T}(evaluate_residual(prob, x, p))
    A_fin, b_fin = evaluate_jacobian(prob, x, p)
    D_fin = hcat(A_fin, b_fin)
    svA = _generic_svd(A_fin)
    svD = _generic_svd(D_fin)
    scale_D = isempty(svD.S) ? one(T) : max(one(T), svD.S[1])
    rank_A = _numerical_rank(svA.S, n, n; scale = scale_D)
    rank_D = _numerical_rank(svD.S, n, n + 1; scale = scale_D)
    φ = copy(svA.Vt[n, :])
    ψ = copy(svA.U[:, n])
    # Orient φ in the unit metric; tangent at fold is (φ, 0).
    φ_metric = Vector{T}(φ ./ T(metric_norm(prob.metric, φ, zero(T))))
    ψ_b = T(dot(ψ, b_fin))
    Fxx_φφ = evaluate_second_derivative(prob, x, p, φ, zero(T), φ, zero(T))
    ψ_Fxx = T(dot(ψ, Fxx_φφ))
    # Curvature p″ in metric-normalized arclength where x′ = φ_metric:
    Fxx_m = evaluate_second_derivative(prob, x, p, φ_metric, zero(T), φ_metric, zero(T))
    ψ_Fxx_m = T(dot(ψ, Fxx_m))
    curvature = iszero(ψ_b) ? T(NaN) : -ψ_Fxx_m / ψ_b

    nondeg_tol = sqrt(eps(T)) * scale_D
    is_quad = (rank_A == n - 1) && (rank_D == n) &&
              (abs(ψ_b) > nondeg_tol) && (abs(ψ_Fxx) > nondeg_tol)
    cond_D = isempty(svD.S) || iszero(svD.S[end]) ? T(Inf) : svD.S[1] / svD.S[end]
    verdict = assess_precision(T; condition_number = max(one(T), cond_D))
    mons = evaluate_monitors(prob, x, p)

    pt = BranchPoint(
        x, p, φ_metric, zero(T), zero(T), mons,
        norm(F_fin, Inf), zero(T), zero(T), iters,
        final_res, cond_D, verdict, :LP, 0, converged,
    )
    diag = (
        method = method,
        rank_A = rank_A,
        rank_D = rank_D,
        sigma_min_A = svA.S[end],
        sigma_min_D = svD.S[end],
        psi_b = ψ_b,
        psi_Fxx = ψ_Fxx,
        curvature = curvature,
        is_quadratic_fold = is_quad,
        phi = φ,
        psi = ψ,
        iterations = iters,
    )
    return SpecialPoint(:LP, pt, bracket, norm(F_fin, Inf), converged, label, diag)
end

# ---------------------------------------------------------------------------
# Simple Branch Point (BP) location: Govaerts (2000) §7.8.4 Eq. (7.132)
# ---------------------------------------------------------------------------

"""
    locate_branch_point(prob::ZeroProblem, u_init, p_init;
                        incoming_tangent = nothing, tol = nothing, maxiter = 30,
                        bracket = (0, 0), label = :BP)

Refine a simple branch point (`BP`) of `prob` by solving the `(2n + 2)`-dimensional
regular defining system of [Govaerts (2000)](@cite:Govaerts2000), §7.8.4,
p. 249, Eq. (7.132):

```text
F(u, p) + γ l = 0,       D(u, p)ᵀ l = 0,       lᵀ l − 1 = 0,
```

where `D = [F_u  F_p]` and `γ` is an artificial unfolding scalar that vanishes
at an exact branch point. Upon convergence, computes the full two-dimensional
kernel `ker D = span(φ₁, φ₂)`, the left null vector `ψ ∈ ker Dᵀ`, the projected
Hessian `a_{ij} = ψᵀ F_{zz}[φ_i, φ_j]`, its discriminant
`Δ_b = a₁₂² − a₁₁ a₂₂`, and the two exact branch tangent lines via
[`branch_directions`](@ref). The returned [`SpecialPoint`](@ref) stores
`diagnostics` keys `is_simple_bp`, `discriminant`, `hessian`, `rank_A`,
`rank_D`, `unfolding_gamma`, `left_null`, `right_null_basis`, `tangents`,
and `iterations`. The default tolerance is
`tol = max(64 * eps(T), eps(T)^(3/4))`.

```jldoctest
julia> using WaveContinuation

julia> prob = ZeroProblem((u, p) -> [u[1] * (u[1] - p)]);

julia> bp = locate_branch_point(prob, [0.05], 0.05; incoming_tangent = ([0.0], 1.0));

julia> bp.converged && abs(bp.point.parameter) < 1e-10 && bp.diagnostics.discriminant > 0
true
```
"""
function locate_branch_point(prob::ZeroProblem, u_init::AbstractVector, p_init::Real;
                             incoming_tangent = nothing, tol = nothing,
                             maxiter::Integer = 30, bracket::Tuple{Int, Int} = (0, 0),
                             label::Symbol = :BP)
    _check_positive_int("maxiter", maxiter)
    if !isnothing(tol)
        _check_positive_weight("tol", tol)
    end
    T = float(promote_type(eltype(u_init), typeof(p_init)))
    x = collect(T, u_init)
    p = T(p_init)
    all(isfinite, x) && isfinite(p) ||
        throw(ArgumentError("Initial guess (u_init, p_init) must be finite."))
    n = length(x)
    tol_eff = isnothing(tol) ? max(T(64) * eps(T), eps(T)^(T(3) / T(4))) : T(tol)

    A0, b0 = evaluate_jacobian(prob, x, p)
    size(A0) == (n, n) ||
        throw(DimensionMismatch(lazy"locate_branch_point requires a square state Jacobian A ∈ ℝ^(n×n), got $(size(A0))."))
    sv0 = _generic_svd(hcat(A0, b0))
    l = copy(sv0.U[:, n])
    nl = norm(l)
    iszero(nl) || (l ./= nl)
    γ = zero(T)

    # Full residual R_bp(z, l, γ) = [F(z) + γ l; D(z)ᵀ l; lᵀ l - 1] ∈ ℝ^(2n + 2).
    function bp_res(xv, pv, lv, γv)
        Fv = Vector{T}(evaluate_residual(prob, xv, pv))
        Av, bv = evaluate_jacobian(prob, xv, pv)
        Dv = hcat(Av, bv)
        return vcat(Fv .+ γv .* lv, transpose(Dv) * lv, dot(lv, lv) - one(T))
    end

    converged = false
    iters = 0
    final_res = T(Inf)

    for iter in 1:maxiter
        iters = iter
        F = Vector{T}(evaluate_residual(prob, x, p))
        A, b = evaluate_jacobian(prob, x, p)
        D = hcat(A, b)
        r1 = F .+ γ .* l
        r2 = transpose(D) * l
        r3 = dot(l, l) - one(T)
        R = vcat(r1, r2, r3)
        final_res = norm(R, Inf)
        if final_res <= tol_eff
            converged = true
            break
        end

        # Assemble (2n + 2) × (2n + 2) exact Newton Jacobian of Eq. (7.132):
        # unknowns = [x (n); p (1); l (n); γ (1)].
        J = zeros(T, 2n + 2, 2n + 2)
        J[1:n, 1:(n + 1)] .= D
        J[1:n, (n + 2):(2n + 1)] .= γ .* Matrix{T}(I, n, n)
        J[1:n, 2n + 2] .= l

        # ∂_z (D(z)ᵀ l): column k is ∂_{z_k}(D(z)ᵀ l) via exact second directional derivative or centred FD on Dᵀ l.
        e_u = zeros(T, n)
        for j in 1:n
            e_u[j] = one(T)
            # Entry i (1..n) is lᵀ D²F[e_i, e_j], entry n+1 is lᵀ D²F[(0,1), e_j].
            for i in 1:n
                ei = zeros(T, n); ei[i] = one(T)
                d2 = evaluate_second_derivative(prob, x, p, ei, zero(T), e_u, zero(T))
                J[n + i, j] = T(dot(l, d2))
            end
            d2p = evaluate_second_derivative(prob, x, p, zeros(T, n), one(T), e_u, zero(T))
            J[2n + 1, j] = T(dot(l, d2p))
            e_u[j] = zero(T)
        end
        # Parameter column n + 1 of ∂_z (Dᵀ l):
        for i in 1:n
            ei = zeros(T, n); ei[i] = one(T)
            d2 = evaluate_second_derivative(prob, x, p, ei, zero(T), zeros(T, n), one(T))
            J[n + i, n + 1] = T(dot(l, d2))
        end
        d2pp = evaluate_second_derivative(prob, x, p, zeros(T, n), one(T), zeros(T, n), one(T))
        J[2n + 1, n + 1] = T(dot(l, d2pp))

        J[(n + 1):(2n + 1), (n + 2):(2n + 1)] .= transpose(D)
        J[2n + 2, (n + 2):(2n + 1)] .= T(2) .* l

        fac = lu(J; check = false)
        issuccess(fac) || break
        Δ = fac \ (-R)
        all(isfinite, Δ) || break

        # Mild backtracking line search if residual grows drastically far from the BP.
        α = one(T)
        for _ in 1:6
            xt = x .+ α .* view(Δ, 1:n)
            pt = p + α * Δ[n + 1]
            lt = l .+ α .* view(Δ, (n + 2):(2n + 1))
            γt = γ + α * Δ[2n + 2]
            Rt = bp_res(xt, pt, lt, γt)
            if norm(Rt, Inf) < final_res || α <= T(1) / T(32)
                x, p, l, γ = xt, pt, lt, γt
                break
            end
            α /= T(2)
        end
        if norm(Δ, Inf) <= tol_eff
            R_chk = bp_res(x, p, l, γ)
            final_res = norm(R_chk, Inf)
            if final_res <= tol_eff
                converged = true
                break
            end
        end
    end

    # Post-convergence kernel, projected Hessian, and branch directions.
    F_fin = Vector{T}(evaluate_residual(prob, x, p))
    A_fin, b_fin = evaluate_jacobian(prob, x, p)
    D_fin = hcat(A_fin, b_fin)
    svD = _generic_svd(D_fin)
    scale_D = isempty(svD.S) ? one(T) : max(one(T), svD.S[1])
    rank_D = _numerical_rank(svD.S, n, n + 1; scale = scale_D)
    # Full right singular vectors of D ∈ ℝ^(n × (n+1)): rows n and n+1 of Vt span the 2D kernel!
    φ1 = copy(svD.Vt[n, :])
    φ2 = copy(svD.Vt[n + 1, :])
    ψ = copy(svD.U[:, n])
    # Re-align φ1 with incoming_tangent if supplied.
    if !isnothing(incoming_tangent)
        tu_in, tp_in = incoming_tangent
        tin_vec = vcat(collect(T, tu_in), T(tp_in))
        c1 = dot(φ1, tin_vec)
        c2 = dot(φ2, tin_vec)
        cn = hypot(c1, c2)
        if cn > zero(T)
            q1 = (c1 .* φ1 .+ c2 .* φ2) ./ cn
            q2 = (-c2 .* φ1 .+ c1 .* φ2) ./ cn
            φ1, φ2 = q1, q2
        end
    end

    u1, p1 = φ1[1:n], φ1[n + 1]
    u2, p2 = φ2[1:n], φ2[n + 1]
    a11 = T(dot(ψ, evaluate_second_derivative(prob, x, p, u1, p1, u1, p1)))
    a12 = T(dot(ψ, evaluate_second_derivative(prob, x, p, u1, p1, u2, p2)))
    a22 = T(dot(ψ, evaluate_second_derivative(prob, x, p, u2, p2, u2, p2)))
    disc = a12 * a12 - a11 * a22

    tangents = _solve_bp_tangents(prob.metric, φ1, φ2, a11, a12, a22, incoming_tangent)
    H_scale = max(abs(a11), abs(a12), abs(a22))
    denom_disc = abs(a11 * a22) + a12 * a12
    disc_ok = H_scale > zero(T) && disc > T(64) * eps(T) * max(denom_disc, H_scale * H_scale * eps(T))
    res_tol = T(10) * tol_eff
    is_simple = converged && (rank_D == n - 1) && (abs(γ) <= res_tol) &&
                (norm(F_fin, Inf) <= res_tol) && disc_ok && !isempty(tangents.all)

    t_u_rec = isempty(tangents.incoming) ? zeros(T, n) : Vector{T}(tangents.incoming[1])
    t_p_rec = isempty(tangents.incoming) ? zero(T) : T(tangents.incoming[2])
    svA = _generic_svd(A_fin)
    rank_A = _numerical_rank(svA.S, n, n; scale = scale_D)
    cond_D = isempty(svD.S) || iszero(svD.S[end]) ? T(Inf) : svD.S[1] / svD.S[end]
    verdict = assess_precision(T; condition_number = max(one(T), cond_D))
    mons = evaluate_monitors(prob, x, p)

    pt = BranchPoint(
        x, p, t_u_rec, t_p_rec, zero(T), mons,
        norm(F_fin, Inf), zero(T), zero(T), iters,
        final_res, cond_D, verdict, :BP, 0, converged,
    )
    diag = (
        rank_A = rank_A,
        rank_D = rank_D,
        unfolding_gamma = γ,
        sigma_min_D = svD.S[end],
        phi1 = φ1,
        phi2 = φ2,
        psi = ψ,
        a11 = a11,
        a12 = a12,
        a22 = a22,
        discriminant = disc,
        is_simple_bp = is_simple,
        tangents = tangents.all,
        incoming_tangent = tangents.incoming,
        secondary_tangent = tangents.secondary,
        quadratic_residuals = tangents.residuals,
        iterations = iters,
    )
    return SpecialPoint(:BP, pt, bracket, norm(F_fin, Inf), converged, label, diag)
end

function _solve_bp_tangents(metric::AbstractContinuationMetric,
                            φ1::Vector{T}, φ2::Vector{T},
                            a11::T, a12::T, a22::T,
                            incoming_tangent) where {T<:AbstractFloat}
    n = length(φ1) - 1
    λ1, λ2, e1, e2 = _sym_eigen_2x2(a11, a12, a22)
    # Require indefinite quadratic form: λ1 > 0 > λ2.
    if !(λ1 > zero(T) && λ2 < zero(T))
        return (all = Tuple{Vector{T}, T}[], incoming = (), secondary = (), residuals = T[])
    end
    s_pos = sqrt(λ1)
    s_neg = sqrt(-λ2)
    # Coefficients in (φ1, φ2) basis: c_± = √(-λ2) e1 ± √(λ1) e2.
    c_plus = s_neg .* e1 .+ s_pos .* e2
    c_minus = s_neg .* e1 .- s_pos .* e2

    function make_dir(c)
        z = c[1] .* φ1 .+ c[2] .* φ2
        u = z[1:n]
        p = z[n + 1]
        nm = T(metric_norm(metric, u, p))
        un, pn = iszero(nm) ? (Vector{T}(u), T(p)) : (Vector{T}(u ./ nm), T(p / nm))
        qres = abs(a11 * c[1]^2 + T(2) * a12 * c[1] * c[2] + a22 * c[2]^2) /
               max(one(T), (abs(a11) + abs(a12) + abs(a22)) * (c[1]^2 + c[2]^2))
        return ((un, pn), qres)
    end
    d1, r1 = make_dir(c_plus)
    d2, r2 = make_dir(c_minus)
    if isnothing(incoming_tangent)
        return (all = [d1, d2], incoming = d1, secondary = d2, residuals = T[r1, r2])
    end
    tu_in, tp_in = incoming_tangent
    ip1 = abs(metric_dot(metric, d1[1], d1[2], tu_in, tp_in))
    ip2 = abs(metric_dot(metric, d2[1], d2[2], tu_in, tp_in))
    if ip1 >= ip2
        # Orient incoming to agree with incoming_tangent.
        sgn = metric_dot(metric, d1[1], d1[2], tu_in, tp_in) < zero(T) ? -one(T) : one(T)
        inc = (sgn .* d1[1], sgn * d1[2])
        return (all = [inc, d2], incoming = inc, secondary = d2, residuals = T[r1, r2])
    else
        sgn = metric_dot(metric, d2[1], d2[2], tu_in, tp_in) < zero(T) ? -one(T) : one(T)
        inc = (sgn .* d2[1], sgn * d2[2])
        return (all = [inc, d1], incoming = inc, secondary = d1, residuals = T[r2, r1])
    end
end

"""
    branch_directions(bp::SpecialPoint)

Return a named tuple `(; incoming, secondary, all, discriminant, quadratic_residuals)`
giving the two metric-normalized branch tangent directions at a simple branch
point `bp` located by [`locate_branch_point`](@ref), computed from the
eigendecomposition of the two-dimensional projected Hessian without dividing
by possibly vanishing coefficients ([Allgower and Georg (2003)](@cite:Allgower2003),
pp. 88–90; [Govaerts (2000)](@cite:Govaerts2000), §7.8.4, p. 248).

```jldoctest
julia> using WaveContinuation

julia> prob = ZeroProblem((u, p) -> [u[1] * (u[1] - p)]);

julia> bp = locate_branch_point(prob, [0.02], 0.02; incoming_tangent = ([0.0], 1.0));

julia> dirs = branch_directions(bp);

julia> isapprox(abs(dirs.secondary[1][1]), abs(dirs.secondary[2]); atol = 1e-6)
true
```
"""
function branch_directions(bp::SpecialPoint)
    bp.kind === :BP ||
        throw(ArgumentError(lazy"branch_directions expects a :BP SpecialPoint, got :$(bp.kind)."))
    d = bp.diagnostics
    return (
        incoming = d.incoming_tangent,
        secondary = d.secondary_tangent,
        all = d.tangents,
        discriminant = d.discriminant,
        quadratic_residuals = d.quadratic_residuals,
    )
end

# ---------------------------------------------------------------------------
# Branch switching at a simple branch point (Keller 1986 Ch. 5; Dankowicz 2013 Ch. 17)
# ---------------------------------------------------------------------------

"""
    switch_branch(prob::ZeroProblem, bp::SpecialPoint, method;
                  step = nothing, direction = :both, strategy = :algebraic,
                  tol = nothing, max_newton = 20)

Switch from a located simple branch point `bp` onto the secondary branch(es)
and trace them using `method` (`PALC` or `ANM`).

Supported switching strategies:
- `:algebraic` (default, [Keller (1986)](@cite:Keller1986) Method I, pp. 85 and 94–95;
  [Allgower and Georg (2003)](@cite:Allgower2003), pp. 88–90): predicts along the
  secondary algebraic tangent `z* ± h t₂` and corrects on the transverse plane
  `qᵀ W (z − z_pred) = 0` where `q ⊥ t_in`.
- `:transverse` ([Keller (1986)](@cite:Keller1986) Method II;
  [Dankowicz and Schilder (2013)](@cite:Dankowicz2013), pp. 458–461): steps
  directly along the orthogonal complement `q ⊥ t_in` inside `ker D` and
  corrects on `qᵀ W (z − z*) = ±h`.
- `:desingularized` ([Keller (1986)](@cite:Keller1986) Method IV, pp. 95–96,
  Eqs. 5.30–5.32): solves the desingularized jump equation along the incoming
  tangent direction before launching continuation.

When `direction = :both`, returns a 2-tuple `(branch_plus, branch_minus)`;
when `direction = :plus` or `:minus`, returns a single [`WaveBranch`](@ref).

```jldoctest
julia> using WaveContinuation

julia> prob = ZeroProblem((u, p) -> [u[1] * (u[1]^2 - p)]);

julia> bp = locate_branch_point(prob, [0.0], 0.0; incoming_tangent = ([0.0], 1.0));

julia> b_plus, b_minus = switch_branch(prob, bp, PALC(; step = 0.1, max_steps = 5));

julia> b_plus[end].state[1] * b_minus[end].state[1] < 0
true
```
"""
function switch_branch(prob::ZeroProblem, bp::SpecialPoint{T}, method;
                       step = nothing, direction::Symbol = :both,
                       strategy::Symbol = :algebraic, tol = nothing,
                       max_newton::Integer = 20) where {T}
    bp.kind === :BP ||
        throw(ArgumentError(lazy"switch_branch requires a :BP SpecialPoint, got :$(bp.kind)."))
    direction in (:both, :plus, :minus) ||
        throw(ArgumentError(lazy"Got direction = :$direction. Choose :both, :plus or :minus."))
    strategy in (:algebraic, :transverse, :desingularized) ||
        throw(ArgumentError(lazy"Got strategy = :$strategy. Choose :algebraic, :transverse or :desingularized."))
    _check_positive_int("max_newton", max_newton)
    if !isnothing(tol)
        _check_positive_weight("tol", tol)
    end
    if !isnothing(step)
        _check_positive_weight("step", step)
    end

    bp.converged ||
        throw(ArgumentError("Cannot switch branches: branch point refinement did not converge."))
    get(bp.diagnostics, :is_simple_bp, false) ||
        throw(ArgumentError("Cannot switch branches: point did not pass simple branch-point verification (residual = $(bp.residual), gamma = $(get(bp.diagnostics, :unfolding_gamma, NaN)), discriminant = $(bp.diagnostics.discriminant))."))
    dirs = branch_directions(bp)
    length(dirs.all) == 2 && !isempty(dirs.secondary) ||
        throw(ArgumentError("Cannot switch branches: branch point has no distinct secondary tangent (discriminant = $(dirs.discriminant))."))
    t_in = dirs.incoming
    t_sec = dirs.secondary
    u_star = copy(bp.point.state)
    p_star = bp.point.parameter
    n = length(u_star)

    h_sw = if !isnothing(step)
        T(step)
    elseif hasproperty(method, :step)
        T(method.step)
    else
        T(0.05)
    end
    (isfinite(h_sw) && h_sw > zero(T)) || throw(ArgumentError(lazy"Switch step must be finite and positive, got $h_sw."))
    tol_eff = isnothing(tol) ? max(T(64) * eps(T), eps(T)^(T(3) / T(4))) : T(tol)
    f_star_norm = norm(Vector{T}(evaluate_residual(prob, u_star, p_star)), Inf)
    γ_star = abs(T(get(bp.diagnostics, :unfolding_gamma, zero(T))))
    bp_check_tol = max(T(100) * tol_eff, T(100) * eps(T))
    (isfinite(f_star_norm) && f_star_norm <= bp_check_tol && isfinite(γ_star) && γ_star <= bp_check_tol) ||
        throw(ArgumentError("Cannot switch branches: candidate point is not a verified solution of F(u, p) = 0 (‖F‖_∞ = $f_star_norm, |γ| = $γ_star)."))

    # Transverse vector q ∈ ker D orthogonal to t_in in prob.metric, and secondary covector Wt_sec.
    c_proj = metric_dot(prob.metric, t_in[1], t_in[2], t_sec[1], t_sec[2])
    q_u_raw = t_sec[1] .- c_proj .* t_in[1]
    q_p_raw = t_sec[2] - c_proj * t_in[2]
    q_norm = metric_norm(prob.metric, q_u_raw, q_p_raw)
    q_norm > zero(T) ||
        throw(ArgumentError("Secondary tangent is collinear with incoming tangent; cannot form transverse switch plane."))
    q_u = q_u_raw ./ q_norm
    q_p = q_p_raw / q_norm
    Wq_u, Wq_p = metric_covector(prob.metric, q_u, q_p)
    Wt_sec_u, Wt_sec_p = metric_covector(prob.metric, t_sec[1], t_sec[2])
    F_star = Vector{T}(evaluate_residual(prob, u_star, p_star))

    function switch_one_side(sgn::T)
        # Try initial step and halve on failure to stay inside the quadratic basin while clearing the BP.
        u_found = nothing
        p_found = nothing
        for attempt in 1:6
            h_try = h_sw / T(2)^(attempt - 1)
            ok = false
            u_cur = copy(u_star)
            p_cur = p_star
            trans_ref = zero(T)

            if strategy === :algebraic
                # Predict along z* + sgn*h*t_sec and correct in hyperplane orthogonal to t_sec.
                u_cur = u_star .+ (sgn * h_try) .* t_sec[1]
                p_cur = p_star + (sgn * h_try) * t_sec[2]
                target = sgn * h_try
                trans_ref = abs(metric_dot(prob.metric, q_u, q_p, u_cur .- u_star, p_cur - p_star))
                for _ in 1:max_newton
                    F = Vector{T}(evaluate_residual(prob, u_cur, p_cur))
                    g_plane = T(metric_dot(prob.metric, t_sec[1], t_sec[2], u_cur .- u_star, p_cur - p_star)) - target
                    if max(norm(F, Inf), abs(g_plane)) <= tol_eff
                        ok = true
                        break
                    end
                    A, b = evaluate_jacobian(prob, u_cur, p_cur)
                    sol = bordered_solve(A, b, Wt_sec_u, Wt_sec_p, -F, -g_plane; solver = DirectBordered())
                    (!sol.converged || !all(isfinite, sol.x) || !isfinite(sol.y)) && break
                    u_cur .+= sol.x
                    p_cur += sol.y
                    if max(norm(sol.x, Inf), abs(sol.y)) <= tol_eff
                        F_chk = Vector{T}(evaluate_residual(prob, u_cur, p_cur))
                        g_chk = T(metric_dot(prob.metric, t_sec[1], t_sec[2], u_cur .- u_star, p_cur - p_star)) - target
                        if max(norm(F_chk, Inf), abs(g_chk)) <= T(10) * tol_eff
                            ok = true
                            break
                        end
                    end
                end
            elseif strategy === :transverse
                # Predict along z* + sgn*h*q (q ⊥ t_in) and correct on hyperplane qᵀ W (z - z*) = sgn*h.
                u_cur = u_star .+ (sgn * h_try) .* q_u
                p_cur = p_star + (sgn * h_try) * q_p
                target = sgn * h_try
                trans_ref = h_try
                for _ in 1:max_newton
                    F = Vector{T}(evaluate_residual(prob, u_cur, p_cur))
                    g_plane = T(metric_dot(prob.metric, q_u, q_p, u_cur .- u_star, p_cur - p_star)) - target
                    if max(norm(F, Inf), abs(g_plane)) <= tol_eff
                        ok = true
                        break
                    end
                    A, b = evaluate_jacobian(prob, u_cur, p_cur)
                    sol = bordered_solve(A, b, Wq_u, Wq_p, -F, -g_plane; solver = DirectBordered())
                    (!sol.converged || !all(isfinite, sol.x) || !isfinite(sol.y)) && break
                    u_cur .+= sol.x
                    p_cur += sol.y
                    if max(norm(sol.x, Inf), abs(sol.y)) <= tol_eff
                        F_chk = Vector{T}(evaluate_residual(prob, u_cur, p_cur))
                        g_chk = T(metric_dot(prob.metric, q_u, q_p, u_cur .- u_star, p_cur - p_star)) - target
                        if max(norm(F_chk, Inf), abs(g_chk)) <= T(10) * tol_eff
                            ok = true
                            break
                        end
                    end
                end
            else
                # Keller Method IV (:desingularized): solve divided-difference system
                # (F(z* + h t) - F(z*)) / h = 0 on the unit W-sphere 0.5*(‖t‖_W² - 1) = 0.
                tu = sgn .* Vector{T}(t_sec[1])
                tp = sgn * T(t_sec[2])
                trans_ref = abs(h_try * metric_dot(prob.metric, q_u, q_p, t_sec[1], t_sec[2]))
                for _ in 1:max_newton
                    u_cur = u_star .+ h_try .* tu
                    p_cur = p_star + h_try * tp
                    F_cur = Vector{T}(evaluate_residual(prob, u_cur, p_cur))
                    G_dd = (F_cur .- F_star) ./ h_try
                    g_sph = (T(metric_dot(prob.metric, tu, tp, tu, tp)) - one(T)) / T(2)
                    if max(norm(G_dd, Inf), abs(g_sph), norm(F_cur, Inf)) <= tol_eff
                        ok = true
                        break
                    end
                    A, b = evaluate_jacobian(prob, u_cur, p_cur)
                    Wtu, Wtp = metric_covector(prob.metric, tu, tp)
                    sol = bordered_solve(A, b, Wtu, Wtp, -G_dd, -g_sph; solver = DirectBordered())
                    (!sol.converged || !all(isfinite, sol.x) || !isfinite(sol.y)) && break
                    tu .+= sol.x
                    tp += sol.y
                    if max(norm(sol.x, Inf), abs(sol.y)) <= tol_eff
                        u_cur = u_star .+ h_try .* tu
                        p_cur = p_star + h_try * tp
                        F_chk = Vector{T}(evaluate_residual(prob, u_cur, p_cur))
                        g_chk = (T(metric_dot(prob.metric, tu, tp, tu, tp)) - one(T)) / T(2)
                        if max(norm((F_chk .- F_star) ./ h_try, Inf), abs(g_chk), norm(F_chk, Inf)) <= T(10) * tol_eff
                            ok = true
                            break
                        end
                    end
                end
            end

            if ok
                # Verify distinctness from the incoming branch: transverse component must stay nonzero.
                trans_dist = abs(metric_dot(prob.metric, q_u, q_p, u_cur .- u_star, p_cur - p_star))
                if trans_dist > T(0.25) * trans_ref
                    u_found = u_cur
                    p_found = p_cur
                    break
                end
            end
        end
        isnothing(u_found) &&
            error("Branch switching failed to converge onto a distinct secondary branch (sgn = $sgn).")

        # Orient tangent by chord from bp to converged point on the secondary branch.
        du_ch = u_found .- u_star
        dp_ch = p_found - p_star
        nm_ch = metric_norm(prob.metric, du_ch, dp_ch)
        t_seed = (du_ch ./ nm_ch, dp_ch / nm_ch)
        return continue_branch(prob, u_found, p_found, method; tangent = t_seed)
    end

    if direction === :plus
        return switch_one_side(one(T))
    elseif direction === :minus
        return switch_one_side(-one(T))
    else
        return (switch_one_side(one(T)), switch_one_side(-one(T)))
    end
end
