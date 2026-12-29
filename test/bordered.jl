# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)

module BorderedTests

using Test
using LinearAlgebra
using DoubleFloats
using WaterWaveBase
using WaveContinuation

# An exact inverse supplies every coordinate right-hand side of both
# orientations. Use zero-based indices in the generating polynomial.
function dominant_system(m, j)
    N = 3 + m
    return [mod(5i + 11k + i*k*j + 7j, 13) - 6 + 50*(i == k)
            for i in 0:N-1, k in 0:N-1]
end

function blocks(M, n)
    return M[1:n,1:n], M[1:n,n+1:end], copy(transpose(M[n+1:end,1:n])), M[n+1:end,n+1:end]
end

packed(r) = vcat(r.x, r.y)

function check_dominant_cases()
    count = 0
    for m in 1:4, j in 1:10
        H = dominant_system(m, j)
        N = size(H, 1)
        exact = inv(Rational{BigInt}.(H))
        @test H*exact == Matrix{Int}(I, N, N)
        M = Float64.(H)
        A, B, C, D = blocks(M, 3)
        solvers = (DirectBordered(), BEDBordered(), BECBordered(),
                   BEMBordered(), KrylovBordered())
        caches = map(s -> factorize_bordered(A, B, C, D; solver = s), solvers)
        for tr in (false, true), k in 1:N
            count += 1
            rhs = zeros(N)
            rhs[k] = 1
            f, g = rhs[1:3], rhs[4:end]
            ref = Float64.(tr ? exact[k,:] : exact[:,k])
            K = tr ? transpose(M) : M
            for (s, F) in zip(solvers, caches)
                fresh = bordered_solve(A, B, C, D, f, g; solver = s, transpose = tr)
                cached = bordered_solve(F, f, g; transpose = tr)
                for r in (fresh, cached)
                    @test r.converged && !r.used_fallback
                    @test r.y isa Vector{Float64} && length(r.y) == m
                    @test norm(packed(r) - ref, Inf) <= 100eps(Float64) * norm(ref, Inf)
                    residual = rhs - K*packed(r)
                    @test norm(residual, Inf) <= 80eps(Float64)
                    @test r.residual_x ≈ norm(residual[1:3], Inf) atol=2eps(Float64)
                    @test r.residual_y ≈ norm(residual[4:end], Inf) atol=2eps(Float64)
                    @test r.backward_error <= 40eps(Float64)
                end
                @test packed(cached) == packed(fresh)
            end
            @test [f; g] == rhs
        end
        @test [A B; C' D] == M
    end
    @test count == 440
end

@testset "All coordinate right sides, both orientations, widths one through four" begin
    check_dominant_cases()
end

@testset "The mixed correction recovers a lost state component" begin
    A = Diagonal(Float32[1, 2.0^-25])
    v = Float32[0, 1]
    for s in (BEDBordered(), BECBordered())
        r = bordered_solve(A, v, v, 1f0, v, 0f0; solver = s)
        @test r.x[2] == 0f0
        @test !r.converged && !r.used_fallback
        @test r.residual_y == 1.0
        @test r.backward_error == 1/3
    end
    for tr in (true, false)
        F = factorize_bordered(A, v, v, 1f0; solver = BEMBordered(fallback = false))
        r = bordered_solve(F, v, 0f0; transpose = tr)
        @test r.converged && r.method === :bem && !r.used_fallback
        @test r.x == Float32[0, -1] && r.y === 1f0
        @test r.residual_x === 2.0^-25 && iszero(r.residual_y)
        @test r.backward_error isa Float64
    end
    unchecked = bordered_solve(A, v, v, 1f0, v, 0f0; solver = BEDBordered(check_residual = false))
    @test unchecked.converged && unchecked.residual_y == 1.0
end

@testset "Backward error of the original equations" begin
    M = [2.0 1 3; 1 2 0; -1 1 1]
    x, y = [1.0,-1.0], 2.0
    f, g = [8.0,1.0], 3.0
    r = [f;g] - M*[x;y]
    a = opnorm(M, Inf)
    err = rigal_gaches_error(M[1:2,1:2], M[1:2,3], M[3,1:2], M[3,3], x, y, f, g)
    @test err == rigal_gaches_error(r[1:2], r[3], x, y, f, g, a)
    @test err.residual_x == 2 && err.residual_y == 3
    @test err.backward_error == 3 / (6*2 + 8)
    @test rigal_gaches_error([0.0], 0.0, [0.0], 0.0, [0.0], 0.0, 0).backward_error == 0
    @test isinf(rigal_gaches_error([0.0], 1.0, [0.0], 0.0, [0.0], 0.0, 0).backward_error)
    e = rigal_gaches_error([1f0], Float32[2,3], [0f0], Float32[1,1],
                            [1f0], Float32[1,2], 4f0)
    @test e == (residual_x = 1.0, residual_y = 3.0, backward_error = 0.5)
end

@testset "Backward error beyond the range of the denominator" begin
    # The product is finite here, but adding the right-hand side overflows.
    err = rigal_gaches_error([1.5e308;;], [0.0], [0.0], 1.0,
                             [1.0], 0.0, [1e308], 0.0)
    @test err.residual_x ≈ 5e307
    @test iszero(err.residual_y)
    @test err.backward_error ≈ 0.2

    for T in (Float32, Float64, Double64, BigFloat)
        # The operator form also covers a product outside the exponent
        # range, either order of its factors, and a vanishing term.
        hi = ldexp(one(T), exponent(floatmax(T)))
        for (a, x) in ((hi, T(2)), (T(2), hi))
            r = rigal_gaches_error(T[hi], zero(T), T[x], zero(T), T[hi], zero(T), a)
            R = accumulator_precision(T)
            @test r.backward_error isa R
            @test r.backward_error ≈ one(R)/3 rtol=8eps(R)
            z = rigal_gaches_error(T[hi], zero(T), T[x], zero(T), T[0], zero(T), a)
            @test z.backward_error == one(R)/2
        end
    end
end

function check_precision(::Type{T}) where {T}
    R = accumulator_precision(T)
    ε = R(unit_roundoff(T))
    tol = 256ε
    # A nonsymmetric, non-coordinate nullspace exercises both singular vectors.
    A = T[2 1; 4 2]
    b, c, d = T[1,0], T[0,1], one(T)
    f, g = T[3,1], T(2)
    M = [A b; c' d]
    P = TwoLevelBorderedPreconditioner(A, b, c, d; split = 1)
    for tr in (false, true)
        K = tr ? transpose(M) : M
        ref = tr ? T[5,-1,-1] ./ T(2) : T[1,-1,5] ./ T(2)
        @test K*ref == [f;g]
        for s in (DirectBordered(), BEMBordered(), KrylovBordered(),
                  KrylovBordered(preconditioner = P))
            F = factorize_bordered(A, b, c, d; solver = s)
            r = bordered_solve(F, f, g; transpose = tr)
            @test r isa BorderedSolveResult{R,Vector{T},T}
            @test r.converged && r.backward_error <= tol
            @test norm(packed(r) - ref, Inf) <= tol
            if s isa BEMBordered
                @test r.used_fallback && r.method === :svd
            elseif s isa KrylovBordered && !isnothing(s.preconditioner)
                @test r.iterations == 1
            end
        end
        k = tr ? singular_core_solve(transpose(A), c, b, d, f, g) :
                 singular_core_solve(A, b, c, d, f, g)
        @test k.converged && k.backward_error <= tol
        @test norm(packed(k) - ref, Inf) <= tol
        @test norm(vcat(P(f, g; transpose = tr)...) - ref, Inf) <= tol
    end
    K = T[7 2 1 3; -1 6 1 0; 2 3 8 2; 1 0 1 9]
    a, B, C, D = blocks(K, 2)
    q = T[1,2,3,4] ./ T(7)
    for s in (DirectBordered(), BEDBordered(), BECBordered(),
              BEMBordered(refine = 2), KrylovBordered())
        F = factorize_bordered(a, B, C, D; solver = s)
        for tr in (true, false)
            rhs = (tr ? transpose(K) : K) * q
            r = bordered_solve(F, rhs[1:2], rhs[3:4]; transpose = tr)
            @test r isa BorderedSolveResult{R,Vector{T},Vector{T}}
            @test r.converged && !r.used_fallback && r.backward_error <= tol
            @test norm(packed(r)-q, Inf) <= tol
        end
    end
    op = (v,y) -> (a*v + B*y, C'*v + D*y)
    rhs = K*q
    r = bordered_solve(op, rhs[1:2], rhs[3:4]; op_norm_est = opnorm(K, Inf))
    @test r.converged && norm(packed(r)-q, Inf) <= tol
    @test r.backward_error isa R
    # In extended precision this perturbation is invisible to a binary64 solve.
    p = one(T) + T(64) * unit_roundoff(T)
    @test p > one(T)
    unit_result = bordered_solve(ones(T,1,1), T[0], T[0], one(T), T[p], p)
    @test unit_result.x[1] == unit_result.y == p

    # Equal column norms still require a rotation for two identical columns.
    singular = bordered_solve(ones(T,1,1), T[1], T[1], one(T), T[1], one(T);
                              solver = DirectBordered())
    @test !singular.converged && singular.method === :svd
    @test norm(packed(singular) .- one(T)/2, Inf) <= tol
end

@testset "Real arithmetic at working and accumulator precision" begin
    setprecision(BigFloat, 256) do
        for T in (Float32, Float64, Double64, BigFloat)
            @testset "$T" begin
                check_precision(T)
            end
        end
    end
end

@testset "Exact folds, failed leading borders and rank tests" begin
    A, b, c, d = zeros(1,1), [1.0], [1.0], 0.0
    for s in (DirectBordered(), BEMBordered(), KrylovBordered())
        F = factorize_bordered(A, b, c, d; solver = s)
        for tr in (false, true)
            r = bordered_solve(F, [3.0], 2.0; transpose = tr)
            @test r.converged && r.backward_error <= 4eps(Float64)
            @test packed(r) ≈ [2.0,3.0]
        end
    end
    r = singular_core_solve(A, b, c, d, [3.0], 2.0)
    @test r.converged && iszero(r.backward_error)
    @test packed(r) == [2.0,3.0]
    for (col, row) in ((zeros(1), c), (b, zeros(1)))
        failed = singular_core_solve(A, col, row, d, [3.0], 2.0)
        @test !failed.converged && failed.used_fallback && failed.method === :svd
    end
    @test !bordered_solve(A, b, c, d, [3.0], 2.0; solver = BEMBordered(fallback = false)).converged

    M = [3.0 0 1 0; 0 0 0 1; 2 0 1 1; 1 1 0 0]
    a, B, C, D = blocks(M, 2)
    rhs = [2.0,-1,3,4]
    r = singular_core_solve(a, B, C, D, rhs[1:2], rhs[3:4])
    @test r.converged && !r.used_fallback
    @test packed(r) ≈ M \ rhs
    @test r.backward_error <= 12eps(Float64)

    # The first Schur denominator cancels. The complete matrix is regular.
    for tiny in (0.0, 2eps(Float64))
        K = [1.0 1 0; 1 1+tiny 1; 0 1 0]
        a, B, C, D = blocks(K, 1)
        F = factorize_bordered(a, B, C, D)
        r = bordered_solve(F, [1.0], [2.0,3.0])
        @test r.converged && r.used_fallback
        @test K*packed(r) ≈ [1.0,2.0,3.0]
        s = BEMBordered(fallback = false)
        bad = bordered_solve(a, B, C, D, [1.0], [2.0,3.0]; solver = s)
        @test !bad.converged && !bad.used_fallback
    end

    # Even a consistent right side cannot establish uniqueness.
    for g in (1.0, 2.0), s in (DirectBordered(), BEMBordered(), BEDBordered(), BECBordered())
        r = bordered_solve(ones(1,1), b, c, 1.0, [1.0], g; solver = s)
        @test !r.converged
        if s isa DirectBordered || s isa BEMBordered
            @test r.method === :svd && r.used_fallback
            @test packed(r) ≈ fill((1+g)/4, 2)
        end
    end
end

@testset "Factor ownership and refinement" begin
    M = Float32.(dominant_system(3, 5))
    A, B, C, D = blocks(M, 3)
    F = factorize_bordered(A, B, C, D; solver = BEMBordered(refine = 3))
    baseline = factorize_bordered(A, B, C, D)
    # Mutating the original arrays must leave both caches unchanged.
    for array in (A, B, C, D)
        fill!(array, 0)
    end
    improved = false
    for j in 1:30
        b = Float32[mod(i*j + j + i, 19) - 9 for i in 1:6]
        f, g = b[1:3], b[4:6]
        tr = iseven(j)
        old = bordered_solve(baseline, f, g; transpose = tr)
        new = bordered_solve(F, f, g; transpose = tr)
        @test new.converged && new.method === :bemw && !new.used_fallback
        @test 1 <= new.iterations <= 4
        @test new.backward_error <= old.backward_error
        improved |= new.backward_error < old.backward_error && new.iterations > 1
        @test (tr ? M' : M)*packed(new) ≈ b
    end
    @test improved
end

@testset "Matrix-free products, restarts and right preconditioners" begin
    A = [5.0 1 0; -2 4 0; 0 0 eps(Float64)]
    B = [1.0 -1; 2 1; 1 0]
    C = [1.0 0; 0 1; -2 1]
    D = [1.0 2; 0 3]
    M = [A B; C' D]
    op(v,y) = (A*v + B*y, C'*v + D*y)
    opt(v,y) = (A'*v + C*y, B'*v + D'*y)
    P = TwoLevelBorderedPreconditioner(A, B, C, D, 2)
    Pblocks = TwoLevelBorderedPreconditioner(A[1:2,1:2], A[1:2,3:3],
                                            A[3:3,1:2], A[3:3,3:3], B, C, D)
    f, g = [1.0,3.0,-5.0], [6.0,4.0]
    rhs = [f;g]
    for tr in (true, false)
        K = tr ? M' : M
        ref = K \ rhs
        @test vcat(Pblocks(f, g; transpose = tr)...) ≈ ref
        for pre in (nothing, P, M, (v,y) -> P(v,y; transpose = tr), z -> K \ z)
            s = KrylovBordered(preconditioner = pre, rtol = 1e-12)
            r = bordered_solve(op, f, g; solver = s, transpose = tr,
                               transpose_op = opt, op_norm_est = opnorm(K, Inf))
            @test r.converged && r.method === :gmres
            @test packed(r) ≈ ref rtol=2e-12
            @test norm(rhs - K*packed(r)) <= 2e-12*norm(rhs)
            x, y = (tr ? opt : op)(r.x, r.y)
            err = rigal_gaches_error(f-x, g-y, r.x, r.y, f, g, opnorm(K, Inf))
            @test r.residual_x == err.residual_x
            @test r.residual_y == err.residual_y
            @test r.backward_error == err.backward_error
            if !isnothing(pre)
                @test r.iterations == 1
            end
        end
    end

    # The two-coordinate restart is shorter than the number of distinct
    # eigenvalues. Form only split products, including the scalar border.
    λ = [1.0,2.0,3.0,4.0]
    calls = Ref(0)
    function diagonal(v,y)
        calls[] += 1
        return λ .* v, 5y
    end
    s = KrylovBordered(restart = 2, maxiter = 120, rtol = 1e-12, reorthogonalize = false)
    r = bordered_solve(diagonal, λ, 5.0; solver = s)
    @test r.converged && r.iterations > 2
    @test calls[] > r.iterations
    @test packed(r) ≈ ones(5) rtol=1e-11
    @test r.backward_error <= 1e-12
    short = KrylovBordered(restart = 2, maxiter = 1, rtol = 1e-14)
    failed = bordered_solve(diagonal, λ, 5.0; solver = short)
    @test !failed.converged && failed.iterations == 1
    zero_rhs = bordered_solve(diagonal, zeros(4), 0.0)
    @test zero_rhs.converged && zero_rhs.iterations == 0 && zero_rhs.backward_error == 0
    nullspace = bordered_solve((v,y) -> (zero(v), zero(y)), [1.0], 1.0)
    @test !nullspace.converged && nullspace.iterations == 1
    @test nullspace.residual_x == nullspace.residual_y == 1
    # A variable action can give a spurious zero projected residual.
    count = Ref(0)
    inconsistent(v,y) = ((count[] += 1) .* v, count[] * y)
    @test !bordered_solve(inconsistent, [1.0], 2.0).converged
end

@testset "Input guards and public diagnostics" begin
    A, v = ones(1,1), [1.0]
    F = factorize_bordered(A, v, v, 0.0)
    @test_throws DimensionMismatch factorize_bordered(zeros(2,1), v, v, 0.0)
    @test_throws DimensionMismatch factorize_bordered(A, v, [1.0,2.0], 0.0)
    @test_throws DimensionMismatch factorize_bordered(A, A, A, zeros(1,2))
    @test_throws DimensionMismatch factorize_bordered(A, A, A, zeros(0,0))
    @test_throws DimensionMismatch bordered_solve(F, [1.0,2.0], 1.0)
    @test_throws DimensionMismatch bordered_solve(F, v, v)
    @test_throws DimensionMismatch bordered_solve(A, A, A, zeros(1,1), v, 1.0)
    @test_throws DimensionMismatch rigal_gaches_error(v, v, v, [0.0,0.0], v, v, 1.0)
    @test_throws ArgumentError singular_core_solve(A, v, v, 0.0, v, 1.0)
    @test_throws ArgumentError singular_core_solve(zeros(2,2), ones(2), ones(2), 0.0, ones(2), 1.0)
    @test_throws ArgumentError BEMBordered(refine = -1)
    @test_throws ArgumentError KrylovBordered(restart = 0)
    @test_throws ArgumentError KrylovBordered(maxiter = -1)
    @test_throws ArgumentError KrylovBordered(rtol = 1)
    @test_throws ArgumentError KrylovBordered(rtol = -0.1)
    @test_throws ArgumentError KrylovBordered(atol = -0.1)
    @test_throws ArgumentError TwoLevelBorderedPreconditioner(A, v, v, 0.0, 1)
    @test_throws ArgumentError TwoLevelBorderedPreconditioner(zeros(2,2), ones(2), ones(2), 0.0, 1)
    for x in (NaN, Inf, -Inf)
        @test_throws ArgumentError factorize_bordered(fill(x,1,1), v, v, 0.0)
        @test_throws ArgumentError factorize_bordered(A, [x], v, 0.0)
        @test_throws ArgumentError factorize_bordered(A, v, v, x)
        @test_throws ArgumentError bordered_solve(F, [x], 1.0)
        @test_throws ArgumentError bordered_solve(F, v, x)
        @test_throws ArgumentError KrylovBordered(rtol = x)
        @test_throws ArgumentError KrylovBordered(atol = x)
        @test_throws ArgumentError bordered_solve((v,y) -> ([x], y), v, 1.0)
        @test_throws ArgumentError rigal_gaches_error(v, 1, v, 1, v, 1, x)
    end
    @test_throws ArgumentError rigal_gaches_error(v, 1, v, 1, v, 1, -1)
    @test_throws ArgumentError bordered_solve((v,y) -> (v,y), v, 1.0; solver = BEMBordered())
    @test_throws ArgumentError bordered_solve((v,y) -> (v,y), v, 1.0; transpose = true)
    @test_throws DimensionMismatch bordered_solve((v,y) -> (v,[y]), v, 1.0)
    @test_throws DimensionMismatch bordered_solve((v,y) -> ([v;v],y), v, 1.0)
    @test_throws ArgumentError bordered_solve((v,y) -> v, v, 1.0)
    @test_throws ArgumentError bordered_solve(F, BigFloat[1], big"1.0")
    result = bordered_solve(F, v, 2.0)
    @test propertynames(result) == (:x, :y, :residual_x, :residual_y, :backward_error,
                                    :converged, :iterations, :method, :used_fallback)
    P = TwoLevelBorderedPreconditioner([2.0 0; 0 0], [0.0,1.0], [0.0,1.0], 0.0, 1)
    for obj in (F, P, result, DirectBordered(), BEMBordered(),
                BEDBordered(), BECBordered(), KrylovBordered())
        @test !occursin('\n', sprint(show, obj))
        @test occursin(string(nameof(typeof(obj))), sprint(show, obj))
    end
end

end # module BorderedTests
