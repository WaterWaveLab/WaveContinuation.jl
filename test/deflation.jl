# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)

using LinearAlgebra
using Test
using WaveContinuation

@testset "Deflation and Deflated Continuation (Farrell-Birkisson-Funke & Farrell-Beentjes-Birkisson)" begin
    @testset "Exact 5-point deflation_factor and deflated_residual verification" begin
        # Scalar F(u) = u^2 - 1, known root r = [1.0], p = 2, σ = 1:
        # m(u) = 1 / |u - 1|^2 + 1, G(u) = m(u) (u^2 - 1)
        # At u = 2: m = 2, m' = -2, G = 6
        # Sherman-Morrison factor: s_raw = -F/F' = -(u^2-1)/(2u), ℓ = -m'(u)/m(u) = 2 / ((u-1)^3 * m)
        op = DeflationOperator([[1.0]]; power = 2, shift = 1)
        prob = ZeroProblem((u, p) -> [u[1]^2 - p];
                           jacobian = (u, p) -> (reshape([2u[1]], 1, 1), [-1.0]))

        for u_val in (-3.0, -0.5, 0.25, 2.0, 4.0)
            df = deflation_factor(op, [u_val])
            @test !df.at_pole
            d = abs(u_val - 1.0)
            m_exact = 1.0 / d^2 + 1.0
            dm_exact = -2.0 * (u_val - 1.0) / d^4
            @test isapprox(df.m, m_exact; rtol = 1e-14)
            @test isapprox(df.grad_log_m[1], dm_exact / m_exact; rtol = 1e-14)
            @test isapprox(df.m * df.grad_log_m[1], dm_exact; rtol = 1e-14)

            G = deflated_residual(prob, [u_val], 1.0, op)
            @test isapprox(G.deflated[1], m_exact * (u_val^2 - 1.0); rtol = 1e-14)

            # Check exact Sherman-Morrison step equals direct Newton step on G(u):
            # G'(u) = m(u) F'(u) + m'(u) F(u), so s_direct = -G / G'.
            F_val = u_val^2 - 1.0
            Fp_val = 2.0 * u_val
            s_direct = -(m_exact * F_val) / (m_exact * Fp_val + dm_exact * F_val)
            s_raw = -F_val / Fp_val
            ell = dm_exact / m_exact
            s_sm = s_raw / (1.0 - ell * s_raw)
            @test isapprox(s_sm, s_direct; rtol = 1e-14)
        end

        # Pole detection at u = 1.0
        df_pole = deflation_factor(op, [1.0])
        @test df_pole.at_pole
        @test df_pole.min_distance == 0.0
    end

    @testset "deflated_newton: distinct root recovery, pole guard, duplicate guard, singular J fallback" begin
        prob = ZeroProblem((u, p) -> [u[1]^2 - p];
                           jacobian = (u, p) -> (reshape([2u[1]], 1, 1), [-1.0]))

        # Deflating +1 from starting guess +0.5 finds -1!
        res = deflated_newton(prob, [0.5], 1.0, [[1.0]])
        @test res.converged
        @test res.status == :converged
        @test isapprox(res.state[1], -1.0; atol = 1e-12)

        # Starting right on a known root returns :at_pole cleanly.
        res_pole = deflated_newton(prob, [1.0], 1.0, [[1.0]])
        @test !res_pole.converged
        @test res_pole.status == :at_pole

        # Deflating BOTH +1 and -1 cannot find a third real root.
        res_none = deflated_newton(prob, [0.3], 1.0, [[1.0], [-1.0]]; maxiter = 25)
        @test !res_none.converged

        # Singular J(u) at u = 0: starting at u = 0 (where F'(0) = 0) with known root [1.0]
        # triggers the singular-J deflated fallback and still recovers [-1.0] cleanly!
        res_sing = deflated_newton(prob, [0.0], 1.0, [[1.0]])
        @test res_sing.converged
        @test isapprox(res_sing.state[1], -1.0; atol = 1e-11)

        # Multi-root 2D problem: u1^2 - 1 = 0, u2^2 - 1 = 0 (4 roots (±1, ±1))
        prob2 = ZeroProblem((u, p) -> [u[1]^2 - p, u[2]^2 - p];
                            jacobian = (u, p) -> ([2u[1] 0.0; 0.0 2u[2]], [-1.0, -1.0]))
        found = Vector{Float64}[]
        for guess in ([0.4, 0.7], [0.4, 0.7], [-0.4, 0.7], [0.4, -0.7], [-0.4, -0.7])
            r = deflated_newton(prob2, guess, 1.0, found)
            r.converged && push!(found, r.state)
            length(found) == 4 && break
        end
        @test length(found) == 4
        for r in found
            @test isapprox(abs(r[1]), 1.0; atol = 1e-11)
            @test isapprox(abs(r[2]), 1.0; atol = 1e-11)
        end
    end

    @testset "deflated_continuation: pitchfork, S-curve, and disconnected isola" begin
        # 1. Pitchfork with symmetry_maps = (u -> -u,): discovers all 3 branches from single seed [0.0]!
        prob_pf = ZeroProblem((u, p) -> [u[1] * (u[1]^2 - p)];
                              jacobian = (u, p) -> (reshape([3u[1]^2 - p], 1, 1), [-u[1]]))
        res_pf = deflated_continuation(prob_pf, [[0.0]], [-0.25, 0.0, 0.25, 0.5, 1.0];
                                       symmetry_maps = (u -> -u,))
        @test res_pf.counts[1] == 1
        @test res_pf.counts[end] == 3
        roots_end = sort([s[1] for s in res_pf.solutions[end]])
        @test isapprox(roots_end, [-1.0, 0.0, 1.0]; atol = 1e-11)

        # 2. S-curve u^3 - u - p = 0: 1 solution outside folds, 3 solutions inside (-0.38, 0.38)
        prob_s = ZeroProblem((u, p) -> [u[1]^3 - u[1] - p];
                             jacobian = (u, p) -> (reshape([3u[1]^2 - 1], 1, 1), [-1.0]))
        res_s = deflated_continuation(prob_s, [[1.324717957244746]], [1.0, 0.2, 0.0, -0.2, -1.0])
        @test res_s.counts[1] == 1
        @test res_s.counts[3] == 3
        @test isapprox(sort([s[1] for s in res_s.solutions[3]]), [-1.0, 0.0, 1.0]; atol = 1e-11)

        # 3. Disconnected isola + primary branch:
        # F(u, p) = (u - 0.1*p) * ((u - 2.0)^2 + (p - 1.0)^2 - 0.25) = 0
        # Primary branch u = 0.1*p exists for all p; disconnected circular isola exists for p ∈ [0.5, 1.5]!
        # Starting ONLY on the primary branch at p = 0.0, deflated continuation discovers the isola at p = 1.0!
        prob_iso = ZeroProblem((u, p) -> [(u[1] - 0.1p) * ((u[1] - 2.0)^2 + (p - 1.0)^2 - 0.25)])
        res_iso = deflated_continuation(prob_iso, [[0.0]], [0.0, 0.4, 0.8, 1.0, 1.2, 1.6];
                                        max_discoveries = 6, maxiter = 60)
        @test res_iso.counts[1] == 1
        @test res_iso.counts[4] == 3   # primary u = 0.1 plus isola roots u = 1.5 and u = 2.5!
        @test res_iso.counts[end] == 1
        roots_mid = sort([s[1] for s in res_iso.solutions[4]])
        @test isapprox(roots_mid, [0.1, 1.5, 2.5]; atol = 1e-10)
    end
end
