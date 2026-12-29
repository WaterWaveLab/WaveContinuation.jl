# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)

# Targeted regression suite locking every adversarial audit finding (C1–C8).

module AuditRegressionTests

using Test
using LinearAlgebra
using DoubleFloats: Double64
using WaterWaveBase: PhaseRotation
using WaveContinuation

@testset "Adversarial Audit Regressions (C1-C8)" begin
    @testset "C2: PALC rejects NaN / unconverged seeds and failed Krylov tangents" begin
        # Impossible residual u^2 + 1 = 0 with max_steps = 0 must NOT be marked valid.
        prob_imp = ZeroProblem((u, p) -> [u[1]^2 + 1.0];
                               jacobian = (u, p) -> (reshape([2.0 * u[1]], 1, 1), [0.0]))
        br_imp = continue_branch(prob_imp, [2.0], 0.0,
                                 PALC(; max_steps = 0, max_newton = 1))
        @test br_imp.status === :seed_failed
        @test !br_imp[1].valid

        # Always-NaN residual with analytic Jacobian must NOT be marked valid.
        prob_nan = ZeroProblem((u, p) -> [NaN];
                               jacobian = (u, p) -> (reshape([1.0], 1, 1), [-1.0]))
        br_nan = continue_branch(prob_nan, [0.0], 0.0, PALC(; max_steps = 2))
        @test br_nan.status === :seed_failed
        @test !br_nan[1].valid

        # Exact fold start with KrylovBordered must succeed via transverse coordinate retry.
        prob_fold = ZeroProblem((u, p) -> [u[1]^2 - p];
                                jvp = (u, p, vu, vp) -> [2.0 * u[1] * vu[1] - vp])
        br_kf = continue_branch(prob_fold, [0.0], 0.0,
                                PALC(; step = 0.1, max_steps = 4, direction = 1,
                                     detect_folds = false, detect_branch_points = false,
                                     linear_solver = KrylovBordered(; rtol = 1e-12)))
        @test length(br_kf) >= 3
        @test abs(br_kf[1].tangent_state[1]) > 0.99
        @test abs(br_kf[1].tangent_param) < 1e-8
        @test all(pt -> pt.valid && pt.residual_norm < 1e-9, br_kf)

        # Boolean direction must be rejected.
        @test_throws ArgumentError PALC(; direction = true)
        # KrylovBordered + detect_branch_points = true must be rejected cleanly.
        @test_throws ArgumentError PALC(; linear_solver = KrylovBordered(),
                                        detect_branch_points = true)
    end

    @testset "C3: PALC parameter bounds, competing events, and pre-boundary folds" begin
        # Outward departure from boundary p = 0 with bounds (-1, 0) must stop at p = 0.
        prob_lin = ZeroProblem((u, p) -> [u[1] - p];
                               jacobian = (u, p) -> (reshape([1.0], 1, 1), [-1.0]))
        br_out = continue_branch(prob_lin, [0.0], 0.0,
                                 PALC(; step = 0.1, max_steps = 5, direction = 1,
                                      parameter_bounds = (-1.0, 0.0)))
        @test br_out.status === :boundary
        @test length(br_out) == 1
        @test br_out[1].parameter == 0.0

        # Starting outside parameter_bounds must exit :out_of_bounds with valid == false.
        br_oob = continue_branch(prob_lin, [0.5], 0.5,
                                 PALC(; step = 0.1, max_steps = 5,
                                      parameter_bounds = (-1.0, 0.0)))
        @test br_oob.status === :out_of_bounds
        @test !br_oob[1].valid

        # Single step crossing special (0.03), terminal (0.05), boundary (0.18):
        # must record special at 0.03 and stop as :terminal (invalid), NOT :boundary!
        p_comp = prob_lin
        p_comp = add_monitor(p_comp, MonitorFunction(:sp, (u, p) -> p; event = :special, levels = [0.03]))
        p_comp = add_monitor(p_comp, MonitorFunction(:tm, (u, p) -> p; event = :terminal, levels = [0.05]))
        p_comp = add_monitor(p_comp, MonitorFunction(:bd, (u, p) -> p; event = :boundary, levels = [0.18]))
        br_comp = continue_branch(p_comp, [0.0], 0.0,
                                  PALC(; step = 0.5, max_step = 0.5, max_steps = 1, direction = 1))
        @test br_comp.status === :terminal
        @test !br_comp[end].valid
        @test length(special_points(br_comp; kind = :special)) == 1
        @test isapprox(only(special_points(br_comp; kind = :special)).point.parameter, 0.03; atol = 1e-10)

        # Tie at 0.10 among special, terminal, boundary: terminal wins and special is preserved.
        p_tie = prob_lin
        p_tie = add_monitor(p_tie, MonitorFunction(:sp, (u, p) -> p; event = :special, levels = [0.10]))
        p_tie = add_monitor(p_tie, MonitorFunction(:tm, (u, p) -> p; event = :terminal, levels = [0.10]))
        p_tie = add_monitor(p_tie, MonitorFunction(:bd, (u, p) -> p; event = :boundary, levels = [0.10]))
        br_tie = continue_branch(p_tie, [0.0], 0.0,
                                 PALC(; step = 0.5, max_step = 0.5, max_steps = 1, direction = 1))
        @test br_tie.status === :terminal
        @test !br_tie[end].valid
        @test length(special_points(br_tie; kind = :special)) == 1

        # Intervening fold before boundary stop on u^2 - p = 0 from (-0.1, 0.01) to u = 0.08!
        p_fb = ZeroProblem((u, p) -> [u[1]^2 - p];
                           jacobian = (u, p) -> (reshape([2.0 * u[1]], 1, 1), [-1.0]))
        p_fb = add_monitor(p_fb, MonitorFunction(:ubnd, (u, p) -> u[1]; event = :boundary, levels = [0.08]))
        br_fb = continue_branch(p_fb, [-0.1], 0.01,
                                PALC(; step = 0.25, max_step = 0.25, max_steps = 5,
                                     direction = -1, detect_folds = true))
        @test br_fb.status === :boundary
        @test length(folds(br_fb)) == 1
        @test abs(only(folds(br_fb)).point.parameter) < 1e-10
    end

    @testset "C4: Disjoint near-miss rejection, extreme scaling, and distinct switch strategies" begin
        # Disjoint hyperbola u(u - p) - δ = 0 must NOT pass simple BP or switch_branch!
        for δ in (1e-4, 1e-9)
            prob_disj = ZeroProblem((u, p) -> [u[1] * (u[1] - p) - δ];
                                    jacobian = (u, p) -> (reshape([2.0 * u[1] - p], 1, 1), [-u[1]]))
            bp_d = locate_branch_point(prob_disj, [0.01], 0.01; tol = 1e-11)
            @test !bp_d.diagnostics.is_simple_bp
            for strat in (:algebraic, :transverse, :desingularized)
                @test_throws ArgumentError switch_branch(prob_disj, bp_d, PALC(; step = 0.08, max_steps = 3);
                                                         strategy = strat, step = 0.08)
            end
        end

        # Small-scale crossing 1e-6 * u * (u - p) = 0 must remain a simple BP.
        prob_small = ZeroProblem((u, p) -> [1e-6 * u[1] * (u[1] - p)];
                                 jacobian = (u, p) -> (reshape([1e-6 * (2.0 * u[1] - p)], 1, 1), [-1e-6 * u[1]]))
        bp_sm = locate_branch_point(prob_small, [0.01], 0.01; incoming_tangent = ([0.0], 1.0))
        @test bp_sm.converged && bp_sm.diagnostics.is_simple_bp

        # Anisotropic Hessian 1e10 u^2 - 1e-10 p^2 = 0 must preserve both null directions!
        prob_aniso = ZeroProblem((u, p) -> [1e10 * u[1]^2 - 1e-10 * p^2];
                                 jacobian = (u, p) -> (reshape([2e10 * u[1]], 1, 1), [-2e-10 * p]))
        bp_an = locate_branch_point(prob_aniso, [0.0], 0.0)
        @test bp_an.converged && bp_an.diagnostics.is_simple_bp
        @test length(branch_directions(bp_an).all) == 2

        # Distinct :desingularized sphere distance == exact h on pitchfork u(u^2 - p) = 0.
        prob_pf = ZeroProblem((u, p) -> [u[1] * (u[1]^2 - p)];
                              jacobian = (u, p) -> (reshape([3.0 * u[1]^2 - p], 1, 1), [-u[1]]))
        bp_pf = locate_branch_point(prob_pf, [0.0], 0.0; incoming_tangent = ([0.0], 1.0))
        b_des, _ = switch_branch(prob_pf, bp_pf, PALC(; step = 0.08, max_steps = 2);
                                 strategy = :desingularized, step = 0.08, direction = :both)
        @test isapprox(hypot(b_des[1].state[1], b_des[1].parameter), 0.08; atol = 1e-10)
    end

    @testset "C5 & C8: Complex metrics, staged glue, direction-normalized FD, generic ref update" begin
        @test isapprox(metric_dot(EuclideanMetric(), [1.0 + 2.0im], [2.0 + 3.0im]), 8.0; atol = 1e-14)
        @test isapprox(metric_dot(WeightedMetric([3.0], 1.0), [1.0 + 2.0im], [2.0 + 3.0im]), 24.0; atol = 1e-14)

        # Direction-normalized JVP and second derivative.
        prob_sin = ZeroProblem((u, p) -> [sin(u[1]) - p])
        jvp_big = evaluate_jvp(prob_sin, [0.0], 0.0, [1e9], 0.0)
        @test isapprox(jvp_big[1], 1e9; rtol = 1e-7)

        prob_sq = ZeroProblem((u, p) -> [u[1]^2 - p])
        d2_mix = evaluate_second_derivative(prob_sq, [0.0], 0.0, [1.0], 0.0, [1e-18], 0.0)
        @test isapprox(d2_mix[1], 2e-18; rtol = 1e-5)

        # Staged glue_problems preserves subproblem fixed monitors!
        sub1 = add_monitor(ZeroProblem((u, p) -> [u[1] - p]),
                           MonitorFunction(:pin_y, (u, p) -> u[2] - 2.0 * p; active = false, target = 0.0))
        sub2 = ZeroProblem((u, p) -> [u[1] - p])
        glued = glue_problems((sub1, sub2), (2, 1))
        r_glued = evaluate_residual(glued, [1.0, 7.0, 1.0], 1.0)
        @test length(r_glued) == 3
        @test isapprox(r_glued, [0.0, 5.0, 0.0]; atol = 1e-14)

        # Generic-precision update_symmetry_reference works for Double64 and BigFloat!
        for T in (Float32, Float64, Double64, BigFloat)
            p_rot = ZeroProblem((u, p) -> begin
                r2 = u[1]^2 + u[2]^2
                [(r2 - p) * u[1] - T(0.5) * u[2], (r2 - p) * u[2] + T(0.5) * u[1]]
            end)
            fz = SymmetryFreezer((PhaseRotation(),), T[1, 0]; generators = (v -> T[-v[2], v[1]],))
            p_fr = freeze_symmetry(p_rot, fz)
            p_up = update_symmetry_reference(p_fr, T[2, 0, 0.5]; p = T(4))
            S = symmetry_slice_matrix(p_up, T[2, 0, 0.5], T(4))
            @test isapprox(S[1, 1], T(4); rtol = T(1e-5))
            @test_throws ArgumentError update_symmetry_reference(p_fr, T[0, 0, 0.5])
        end
    end

    @testset "C7: Deflation and singularity tolerances, unshifted far-field, refreshed state" begin
        @test_throws ArgumentError DeflationOperator([[NaN]])
        @test_throws ArgumentError deflated_newton(ZeroProblem((u, p) -> [u[1] - 1.0]), [0.0], 0.0; tol = Inf)
        @test_throws ArgumentError locate_fold(ZeroProblem((u, p) -> [u[1]^2 - p]), [1.0], 0.0; tol = Inf)
        @test_throws ArgumentError locate_branch_point(ZeroProblem((u, p) -> [u[1] * (u[1] - p)]), [0.0], 0.0; tol = Inf)

        # One iteration on linear F = u - 1 from 0 must refresh residual to 0 and mark converged!
        prob_lin1 = ZeroProblem((u, p) -> [u[1] - 1.0];
                                jacobian = (u, p) -> (reshape([1.0], 1, 1), [0.0]))
        res_lin = deflated_newton(prob_lin1, [0.0], 0.0; maxiter = 1)
        @test res_lin.converged && res_lin.status === :converged
        @test res_lin.raw_residual < 1e-12
        # Even without an analytical Jacobian, maxiter = 1 refreshes residual below 1e-10 (never stale 1.0!).
        res_lin_fd = deflated_newton(ZeroProblem((u, p) -> [u[1] - 1.0]), [0.0], 0.0; maxiter = 1)
        @test res_lin_fd.raw_residual < 1e-10

        # Unshifted power-4 deflation at r = 1e100 must NOT return NaN!
        op_far = DeflationOperator([[0.0]]; power = 4, shift = 0)
        df_far = deflation_factor(op_far, [1e100])
        @test isfinite(df_far.log_m) && isapprox(df_far.log_m, -400.0 * log(10.0); rtol = 1e-12)
        @test isfinite(df_far.grad_log_m[1]) && isapprox(df_far.grad_log_m[1], -4e-100; rtol = 1e-12)

        # Deflated continuation must count both roots discovered on a detached isola (total_discovered == 2).
        prob_iso = ZeroProblem((u, p) -> [(u[1] - 0.1 * p) * ((u[1] - 2.0)^2 + (p - 1.0)^2 - 0.25)])
        dc_iso = deflated_continuation(prob_iso, [[0.0]], [0.0, 0.4, 0.8, 1.0, 1.2, 1.6])
        @test dc_iso.counts == [1, 1, 3, 3, 3, 1]
        @test dc_iso.total_discovered == 2

        prob_pf = ZeroProblem((u, p) -> [u[1] * (u[1]^2 - p)])
        dc_pf = deflated_continuation(prob_pf, [[0.0]], [0.0, 0.25, 0.5]; symmetry_maps = (u -> -u,))
        @test dc_pf.counts == [1, 3, 3]
        @test dc_pf.total_discovered == 2
    end
end

end # module
