# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)

using LinearAlgebra
using Test
using WaveContinuation

@testset "Singularities: Folds, Simple Branch Points, Branch Switching, Degeneracies" begin
    @testset "locate_fold: minimal bordered vs Moore-Spence on parabola and S-curve" begin
        # Exact quadratic fold u^2 - p = 0 at (0, 0) with exact curvature p''(u) = 2
        prob_par = ZeroProblem((u, p) -> [u[1]^2 - p];
                               jacobian = (u, p) -> (reshape([2u[1]], 1, 1), [-1.0]))
        for meth in (:minimal_bordered, :moore_spence)
            lp = locate_fold(prob_par, [0.15], 0.02; method = meth)
            @test lp.converged
            @test lp.kind == :LP
            @test abs(lp.point.state[1]) < 1e-12
            @test abs(lp.point.parameter) < 1e-12
            @test lp.diagnostics.is_quadratic_fold
            @test lp.diagnostics.rank_A == 0
            @test lp.diagnostics.rank_D == 1
            @test isapprox(abs(lp.diagnostics.curvature), 2.0; atol = 1e-6)
        end

        # 2D coupled fold: u1^2 + u2^2 - p = 0, u2 - u1^2 = 0 -> p = u1^2 + u1^4, fold at (0, 0, 0), curvature = 2
        prob_2d = ZeroProblem((u, p) -> [u[1]^2 + u[2]^2 - p, u[2] - u[1]^2];
                              jacobian = (u, p) -> ([2u[1] 2u[2]; -2u[1] 1.0], [-1.0, 0.0]))
        for meth in (:minimal_bordered, :moore_spence)
            lp2 = locate_fold(prob_2d, [0.2, 0.04], 0.04; method = meth)
            @test lp2.converged
            @test norm(lp2.point.state, Inf) < 1e-11
            @test abs(lp2.point.parameter) < 1e-11
            @test lp2.diagnostics.is_quadratic_fold
            @test lp2.diagnostics.rank_A == 1
            @test lp2.diagnostics.rank_D == 2
            @test isapprox(abs(lp2.diagnostics.curvature), 2.0; atol = 1e-5)
        end

        # Non-quadratic cubic inflection u^3 - p = 0 has F_xx = 0 at (0, 0), so is_quadratic_fold == false!
        prob_cub = ZeroProblem((u, p) -> [u[1]^3 - p];
                               jacobian = (u, p) -> (reshape([3u[1]^2], 1, 1), [-1.0]))
        lp_cub = locate_fold(prob_cub, [0.0], 0.0; method = :minimal_bordered, maxiter = 40)
        @test abs(lp_cub.point.state[1]) < 1e-12
        @test !lp_cub.diagnostics.is_quadratic_fold
    end

    @testset "Transcritical crossing u(u - p) = 0: BP detection, location, directions, switching" begin
        prob = ZeroProblem((u, p) -> [u[1] * (u[1] - p)];
                           jacobian = (u, p) -> (reshape([2u[1] - p], 1, 1), [-u[1]]))
        # Continue trivial branch u = 0 across p = 0 with detect_branch_points = true
        br_triv = continue_branch(prob, [0.0], -0.6,
                                  PALC(step = 0.17, max_step = 0.2, max_steps = 15,
                                       direction = 1, detect_branch_points = true))
        bps = branch_points(br_triv)
        @test length(bps) == 1
        bp = only(bps)
        @test bp.converged
        @test abs(bp.point.state[1]) < 1e-11
        @test abs(bp.point.parameter) < 1e-11
        @test bp.diagnostics.discriminant > 0
        @test bp.diagnostics.is_simple_bp

        dirs = branch_directions(bp)
        @test length(dirs.all) == 2
        # Exact tangents are (0, 1) and (1/√2, 1/√2) up to sign!
        slopes = sort([abs(d[1][1] / d[2]) for d in dirs.all])
        @test isapprox(slopes[1], 0.0; atol = 1e-6)
        @test isapprox(slopes[2], 1.0; atol = 1e-6)

        # Test all three branch-switching strategies from the trivial branch!
        for strat in (:algebraic, :transverse, :desingularized)
            br_sec = switch_branch(prob, bp,
                                   PALC(step = 0.15, max_step = 0.2, max_steps = 10,
                                        detect_branch_points = false);
                                   strategy = strat, step = 0.12, direction = :plus)
            @test length(br_sec) >= 5
            # Verify we moved onto the nontrivial branch u = p!
            @test maximum(abs(pt.state[1]) for pt in br_sec) > 0.2
            for pt in br_sec
                @test abs(pt.state[1] - pt.parameter) < 1e-10
            end
        end
    end

    @testset "Supercritical pitchfork u(u^2 - p) = 0 in 2D coupled system" begin
        # u1 * (u1^2 - p) = 0, u2 - u1^2 = 0 -> trivial branch (0, 0, p), pitchfork at (0, 0, 0)
        # nontrivial branch u1 = ±√p, u2 = p.
        prob = ZeroProblem((u, p) -> [u[1] * (u[1]^2 - p), u[2] - u[1]^2];
                           jacobian = (u, p) -> ([3u[1]^2 - p  0.0; -2u[1]  1.0], [-u[1], 0.0]))
        br0 = continue_branch(prob, [0.0, 0.0], -0.5,
                              PALC(step = 0.18, max_step = 0.2, max_steps = 10,
                                   direction = 1, detect_branch_points = true))
        bps = branch_points(br0)
        @test length(bps) == 1
        bp = only(bps)
        @test bp.converged
        @test norm(bp.point.state, Inf) < 1e-11
        @test abs(bp.point.parameter) < 1e-11
        @test bp.diagnostics.is_simple_bp

        # Secondary branch tangent must be vertical (t_p ≈ 0, t_u ≈ (±1, 0)).
        dirs = branch_directions(bp)
        @test length(dirs.all) == 2
        @test any(d -> abs(d[2]) < 1e-6 && abs(d[1][1]) > 0.99, dirs.all)

        for strat in (:algebraic, :transverse)
            br_pf = switch_branch(prob, bp,
                                  PALC(step = 0.12, max_step = 0.2, max_steps = 12,
                                       detect_branch_points = false);
                                  strategy = strat, step = 0.15, direction = :plus)
            @test length(br_pf) >= 5
            @test maximum(abs(pt.state[1]) for pt in br_pf) > 0.3
            for pt in br_pf
                @test abs(pt.state[1]^2 - pt.parameter) < 1e-10
                @test abs(pt.state[2] - pt.state[1]^2) < 1e-10
            end
        end
    end

    @testset "Degenerate singularities: isolated zero, tangent branches, imperfect crossing" begin
        # 1. Isolated point u^2 + p^2 = 0: discriminant < 0 -> NOT a simple real BP!
        prob_iso = ZeroProblem((u, p) -> [u[1]^2 + p^2];
                               jacobian = (u, p) -> (reshape([2u[1]], 1, 1), [2p]))
        bp_iso = locate_branch_point(prob_iso, [0.05], 0.05)
        @test bp_iso.converged
        @test bp_iso.diagnostics.discriminant < 0
        @test !bp_iso.diagnostics.is_simple_bp
        @test isempty(branch_directions(bp_iso).all)

        # 2. Tangent branches u^2 - p^4 = 0: discriminant == 0 (degenerate quadratic form) -> NOT a simple BP!
        prob_tan = ZeroProblem((u, p) -> [u[1]^2 - p^4];
                               jacobian = (u, p) -> (reshape([2u[1]], 1, 1), [-4p^3]))
        bp_tan = locate_branch_point(prob_tan, [0.0], 0.0; maxiter = 40)
        @test abs(bp_tan.diagnostics.discriminant) < 1e-12
        @test !bp_tan.diagnostics.is_simple_bp

        # 3. Imperfect bifurcation u(u - p) - δ = 0 (δ = 1e-3): branches split cleanly into two folds, NO BP!
        δ = 1e-3
        prob_imp = ZeroProblem((u, p) -> [u[1] * (u[1] - p) - δ];
                               jacobian = (u, p) -> (reshape([2u[1] - p], 1, 1), [-u[1]]))
        # On the upper branch u = (p + √(p^2 + 4δ))/2, no fold and no BP; for δ = -1e-3, two folds at p = ±2√|δ|!
        prob_imp2 = ZeroProblem((u, p) -> [u[1] * (u[1] - p) + δ];
                                jacobian = (u, p) -> (reshape([2u[1] - p], 1, 1), [-u[1]]))
        # Right branch starts at p = 0.5, u = (0.5 + sqrt(0.25 - 4δ))/2
        u_start = 0.5 * (0.5 + sqrt(0.25 - 4δ))
        br_imp = continue_branch(prob_imp2, [u_start], 0.5,
                                 PALC(step = 0.05, max_step = 0.1, max_steps = 30,
                                      direction = -1, detect_folds = true,
                                      detect_branch_points = true))
        @test length(folds(br_imp)) == 1
        @test isempty(branch_points(br_imp))
        @test isapprox(only(folds(br_imp)).point.parameter, 2 * sqrt(δ); atol = 1e-10)
    end
end
