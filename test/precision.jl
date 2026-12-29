# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)

using DoubleFloats
using LinearAlgebra
using Test
using WaterWaveBase
using WaveContinuation

@testset "Generic Precision Sweep (Float32, Float64, Double64, 256-bit BigFloat) & PrecisionPolicy" begin
    # Problem: smooth 2D coupled fold u1^2 + u2^2 - p = 0, u2 - u1^2 = 0
    # Exact fold at (u1, u2, p) = (0, 0, 0) with exact curvature 2.
    prob_fold = ZeroProblem((u, p) -> [u[1]^2 + u[2]^2 - p, u[2] - u[1]^2];
                            jacobian = (u, p) -> ([2u[1] 2u[2]; -2u[1] one(eltype(u))],
                                                  [-one(eltype(u)), zero(eltype(u))]))

    # Problem: exact transcritical branch point u(u - p) = 0 at (0, 0).
    prob_bp = ZeroProblem((u, p) -> [u[1] * (u[1] - p)];
                          jacobian = (u, p) -> (reshape([2u[1] - p], 1, 1), [-u[1]]))

    # Problem: scalar quadratic u^2 - p = 0 for deflation across precisions.
    prob_def = ZeroProblem((u, p) -> [u[1]^2 - p];
                           jacobian = (u, p) -> (reshape([2u[1]], 1, 1), [-one(eltype(u))]))

    setprecision(BigFloat, 256) do
        specs = [
            (Float32, 1e-5, 1e-4, 5e-4),
            (Float64, 1e-12, 1e-11, 1e-11),
            (Double64, 1e-26, 1e-24, 1e-24),
            (BigFloat, BigFloat("1e-60"), BigFloat("1e-55"), BigFloat("1e-55")),
        ]
        for (T, tol_fold, tol_bp, tol_def) in specs
            @testset "Precision $T" begin
                # 1. PALC across fold
                u0 = T[T(1) / T(2), T(1) / T(4)]
                p0 = u0[1]^2 + u0[2]^2
                br = continue_branch(prob_fold, u0, p0,
                                     PALC(step = T(0.15), max_step = T(0.25), max_steps = 25,
                                          direction = -1, detect_folds = true,
                                          precision_policy = PrecisionPolicy(; mode = :off)))
                @test eltype(br[1].state) == T
                @test typeof(br[1].parameter) == T
                @test length(folds(br)) == 1
                lp_palc = only(folds(br))
                @test abs(lp_palc.point.parameter) < tol_fold

                # 2. Direct locate_fold (:minimal_bordered and :moore_spence)
                for meth in (:minimal_bordered, :moore_spence)
                    lp = locate_fold(prob_fold, T[T(0.12), T(0.014)], T(0.015);
                                     method = meth, tol = tol_fold / T(10))
                    @test lp.converged
                    @test typeof(lp.point.parameter) == T
                    @test norm(lp.point.state, Inf) < tol_fold
                    @test abs(lp.point.parameter) < tol_fold
                    @test lp.diagnostics.is_quadratic_fold
                end

                # 3. Direct locate_branch_point
                bp = locate_branch_point(prob_bp, T[T(0.04)], T(0.05); tol = tol_bp / T(10))
                @test bp.converged
                @test typeof(bp.point.parameter) == T
                @test abs(bp.point.state[1]) < tol_bp
                @test abs(bp.point.parameter) < tol_bp
                @test bp.diagnostics.is_simple_bp

                # 4. ANM across the fold
                br_anm = continue_branch(prob_fold, u0, p0,
                                         ANM(order = 12, tol = T == Float32 ? T(1e-4) : T(1e-8),
                                             max_arcs = 6, direction = -1))
                @test eltype(br_anm[1].state) == T
                @test length(folds(br_anm)) == 1
                @test abs(only(folds(br_anm)).point.parameter) < (T == Float32 ? 1e-3 : 1e-7)

                # 5. Deflated Newton finding -1 from +0.5 after deflating +1
                res_d = deflated_newton(prob_def, T[T(0.5)], one(T), [T[one(T)]];
                                        tol = tol_def / T(10))
                @test res_d.converged
                @test eltype(res_d.state) == T
                @test abs(res_d.state[1] + one(T)) < tol_def
            end
        end
    end

    @testset "WaterWaveBase PrecisionPolicy enforcement on Float32" begin
        # Requesting target_accuracy = 1e-12 in Float32 flags escalation in verdict!
        pol = PrecisionPolicy(; mode = :escalate, target_accuracy = 1e-12)
        br_f32 = continue_branch(
            prob_def, Float32[1.0f0], 1.0f0,
            PALC(step = 0.1f0, max_steps = 3, precision_policy = pol))
        @test br_f32[1].precision_verdict.action == :escalate
    end
end
