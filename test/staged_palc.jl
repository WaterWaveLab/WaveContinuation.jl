# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)

using LinearAlgebra
using Test
using WaterWaveBase
using WaterWaveTestSuite
using WaveContinuation

@testset "Metrics, Staged COCO Problems, PALC, Events, Symmetries, Unfolding" begin
    @testset "Continuation metrics and validation" begin
        em = EuclideanMetric()
        @test em.param_weight == 1.0
        @test metric_dot(em, [1.0, 2.0], 3.0, [4.0, 5.0], 6.0) == 32.0
        @test metric_norm(em, [3.0, 4.0], 0.0) == 5.0

        em2 = EuclideanMetric(param_weight = 0.25)
        @test metric_dot(em2, [1.0, 0.0], 2.0, [1.0, 0.0], 2.0) == 2.0
        @test_throws ArgumentError EuclideanMetric(param_weight = 0.0)
        @test_throws ArgumentError EuclideanMetric(param_weight = -1.0)
        @test_throws ArgumentError EuclideanMetric(param_weight = NaN)

        wm = WeightedMetric([2.0, 3.0]; param_weight = 0.5)
        @test metric_dot(wm, [1.0, 2.0], 4.0, [1.0, 2.0], 4.0) == 2.0 + 12.0 + 8.0
        @test metric_norm(wm, [1.0, 2.0]) == sqrt(14.0)
        @test_throws ArgumentError WeightedMetric([1.0, -2.0])
        @test_throws DimensionMismatch metric_dot(wm, [1.0], [1.0])
    end

    @testset "COCO staged construction (Dankowicz & Schilder Example 2.1 circle)" begin
        # Zero function f(x1, x2) = x1^2 + (x2 - 1)^2 - 1 = 0 with continuation parameter p = x2
        # Stage 1: build residual in 2D augmented state [x1, x2] with dummy parameter or directly u=[x1], p=x2.
        # Test full staged add_monitor / fix_monitor / activate_monitor / glue_problems algebra:
        # Here residual has 1 equation in u = [x1, x2] (2 unknowns) -> dimension 1 even before adding p,
        # wait: with parameter p included, (u=[x1, x2], p) has 3 unknowns and 1 equation -> dim = 2.
        # Fixing one monitor brings dim from 2 -> 1!
        prob0 = ZeroProblem((u, p) -> [u[1]^2 + (u[2] - 1)^2 - p];
                            jacobian = (u, p) -> (reshape([2u[1], 2(u[2] - 1)], 1, 2), [-1.0]))
        d0 = problem_dimension(prob0, [1.0, 1.0], 1.0)
        @test d0.unknowns == 3 && d0.equations == 1 && d0.expected_dimension == 2

        # Add a monitor for x1 (initially active -> still 2D), then fix a radius monitor p_rad = p = 1.0.
        prob1 = add_monitor(prob0, MonitorFunction(:north_south, (u, p) -> u[1];
                                                   derivative = (u, p) -> ([1.0, 0.0], 0.0),
                                                   active = true,
                                                   event = :special,
                                                   levels = [0.0]))
        prob1 = add_monitor(prob1, MonitorFunction(:radius_sq, (u, p) -> p;
                                                   derivative = (u, p) -> ([0.0, 0.0], 1.0),
                                                   active = true))
        @test problem_dimension(prob1, [1.0, 1.0], 1.0).expected_dimension == 2

        prob_circle = fix_monitor(prob1, :radius_sq, 1.0)
        dc = problem_dimension(prob_circle, [1.0, 1.0], 1.0)
        @test dc.expected_dimension == 1

        # Re-activating brings dimension back to 2.
        prob_free = activate_monitor(prob_circle, :radius_sq)
        @test problem_dimension(prob_free, [1.0, 1.0], 1.0).expected_dimension == 2

        # Continue the staged circle problem all the way past x1 = 0 (top/bottom poles) and verify event detection!
        br = continue_branch(prob_circle, [1.0, 1.0], 1.0,
                             PALC(step = 0.25, max_step = 0.35, max_steps = 30,
                                  detect_folds = false))
        @test length(br) > 10
        for pt in br
            @test abs(pt.state[1]^2 + (pt.state[2] - 1)^2 - 1.0) < 1e-11
            @test abs(pt.parameter - 1.0) < 1e-12
        end
        ns = [sp for sp in special_points(br; kind = :special) if sp.label === :north_south]
        @test length(ns) >= 1
        @test all(sp -> abs(sp.point.state[1]) < 1e-10, ns)

        # Glued problem test: couple two independent 1D zero problems u1^2 - p = 0 and u2 - p^2 = 0
        # with glue constraint g(u, p) = u1 - u2 + c -> test residual & Jacobian dimension.
        pa = ZeroProblem((u, p) -> [u[1]^2 - p];
                         jacobian = (u, p) -> (reshape([2u[1]], 1, 1), [-1.0]))
        pb = ZeroProblem((u, p) -> [u[1] - 0.5p];
                         jacobian = (u, p) -> (reshape([1.0], 1, 1), [-0.5]))
        glued = glue_problems((pa, pb), (1, 1))
        @test problem_dimension(glued, [1.0, 0.5], 1.0).expected_dimension == 1
        br_g = continue_branch(glued, [1.0, 0.5], 1.0, PALC(step = 0.15, max_steps = 15, direction = -1))
        @test length(br_g) > 5
        for pt in br_g
            @test abs(pt.state[1]^2 - pt.parameter) < 1e-11
            @test abs(pt.state[2] - 0.5 * pt.parameter) < 1e-11
        end
    end

    @testset "All four step controllers and both correctors on S-curve" begin
        # S-curve: u^3 - u - p = 0 has two folds at u = ±1/√3, p = ∓2/(3√3)
        prob = ZeroProblem((u, p) -> [u[1]^3 - u[1] - p];
                           jacobian = (u, p) -> (reshape([3u[1]^2 - 1], 1, 1), [-1.0]))
        controllers = (
            ContentController(),
            AutoController(),
            AllgowerGeorgController(),
            CocoAtlasController(),
        )
        correctors = (PseudoArclengthCorrector(), MoorePenroseCorrector())

        for ctl in controllers, corr in correctors
            br = continue_branch(prob, [1.3], 1.3^3 - 1.3,
                                 PALC(step = 0.12, max_step = 0.25, max_steps = 100,
                                      direction = -1, corrector = corr, controller = ctl,
                                      detect_folds = true, parameter_bounds = (-1.5, 1.5)))
            lps = folds(br)
            @test length(lps) == 2
            p_folds = sort([sp.point.parameter for sp in lps])
            p_exact = 2 / (3 * sqrt(3))
            @test isapprox(p_folds[1], -p_exact; atol = 1e-10)
            @test isapprox(p_folds[2], p_exact; atol = 1e-10)
            @test br[end].state[1] < -1.0
        end
    end

    @testset "COCO Chapter 15 events (:boundary, :terminal, :special)" begin
        prob = ZeroProblem((u, p) -> [u[1]^2 - p];
                           jacobian = (u, p) -> (reshape([2u[1]], 1, 1), [-1.0]))
        prob_b = add_monitor(prob, MonitorFunction(:half, (u, p) -> u[1];
                                                   derivative = (u, p) -> ([1.0], 0.0),
                                                   event = :special, levels = [0.5]))
        prob_b = add_monitor(prob_b, MonitorFunction(:stop_neg, (u, p) -> u[1];
                                                     derivative = (u, p) -> ([1.0], 0.0),
                                                     event = :boundary, levels = [-0.4]))
        br = continue_branch(prob_b, [1.0], 1.0,
                             PALC(step = 0.15, max_step = 0.25, max_steps = 80,
                                  direction = -1, detect_folds = true))
        @test br.status == :boundary
        half_ev = [sp for sp in special_points(br; kind = :special) if sp.label === :half]
        stop_ev = [sp for sp in special_points(br; kind = :boundary) if sp.label === :stop_neg]
        @test length(half_ev) == 1
        @test isapprox(only(half_ev).point.state[1], 0.5; atol = 1e-10)
        @test length(stop_ev) == 1
        @test isapprox(only(stop_ev).point.state[1], -0.4; atol = 1e-10)
        @test length(folds(br)) == 1
        @test abs(only(folds(br)).point.parameter) < 1e-11
        @test isapprox(br[end].state[1], -0.4; atol = 1e-10)

        # Verify COCO :terminal stops without locating and marks final segment invalid (valid == false).
        prob_t = add_monitor(prob, MonitorFunction(:abort_neg, (u, p) -> u[1];
                                                   event = :terminal, levels = [-0.4]))
        br_t = continue_branch(prob_t, [1.0], 1.0,
                               PALC(step = 0.15, max_step = 0.25, max_steps = 80,
                                    direction = -1, detect_folds = true))
        @test br_t.status == :terminal
        @test !br_t[end].valid
        @test br_t[end].state[1] <= -0.4
    end

    @testset "Matrix-free KrylovBordered PALC on 1D Bratu FD problem" begin
        N = 24
        h = 1.0 / (N + 1)
        inv_h2 = 1.0 / h^2
        function bratu_res(u, p)
            r = similar(u)
            for i in 1:N
                ul = i == 1 ? 0.0 : u[i - 1]
                ur = i == N ? 0.0 : u[i + 1]
                r[i] = (ul - 2u[i] + ur) * inv_h2 + p * exp(u[i])
            end
            return r
        end
        function bratu_jvp(u, p, vu, vp)
            w = similar(u)
            for i in 1:N
                vl = i == 1 ? 0.0 : vu[i - 1]
                vr = i == N ? 0.0 : vu[i + 1]
                w[i] = (vl - 2vu[i] + vr) * inv_h2 + p * exp(u[i]) * vu[i] + vp * exp(u[i])
            end
            return w
        end
        prob_mf = ZeroProblem(bratu_res; jvp = bratu_jvp, adjoint_jvp = bratu_jvp)
        # Check derivative & adjoint via WaterWaveTestSuite!
        u_chk = [0.2 * sin(π * i * h) for i in 1:N]
        v_chk = [0.1 * sin(2π * i * h) for i in 1:N]
        w_chk = [0.1 * cos(π * i * h) for i in 1:N]
        @test passed(check_derivative(x -> bratu_res(x, 1.5), u_chk, v_chk,
                                      bratu_jvp(u_chk, 1.5, v_chk, 0.0);
                                      steps = [1/8, 1/16, 1/32, 1/64]))
        @test passed(check_adjoint(v -> bratu_jvp(u_chk, 1.5, v, 0.0),
                                   w -> bratu_jvp(u_chk, 1.5, w, 0.0),
                                   v_chk, w_chk; atol = 1e-12))

        br_mf = continue_branch(prob_mf, zeros(N), 0.0,
                                PALC(step = 0.25, max_step = 0.5, max_steps = 45,
                                     direction = 1,
                                     linear_solver = KrylovBordered(rtol = 1e-10, restart = 30, maxiter = 200),
                                     detect_folds = true, parameter_bounds = (-0.5, 4.0)))
        @test length(folds(br_mf)) == 1
        lp_p = only(folds(br_mf)).point.parameter
        @test isapprox(lp_p, 3.5138; atol = 3e-3)
        @test br_mf[end].state[div(N, 2)] > 1.3
    end

    @testset "SymmetryFreezer (PhaseRotation) and HamiltonianUnfolding" begin
        # Rotating complex amplitude equation: -ω A + |A|^2 A - 1 = 0 has U(1) phase symmetry
        # when forcing is absent: (-ω + |A|^2) A = 0, i.e., |A|^2 = ω.
        # Real coordinates u = [x, y], symmetry generator T(u) = [-y, x] (PhaseRotation).
        # With SymmetryFreezer(PhaseRotation(), ref=[1.0, 0.0]), freezing adds phase speed σ
        # and phase condition <u - ref, T(ref)> = y = 0, fixing the U(1) gauge cleanly!
        # Full equivariant residual: R_raw(u, ω) = (|u|^2 - ω) u, with σ T(u) added by freezer.
        # Wait: at any steady state of R_raw = 0, σ = 0 identically!
        # Let us also include a drift term -0.5 * T(u) so exact wave speed is σ = +0.5!
        gen_rot(u) = [-u[2], u[1]]
        prob_sym = ZeroProblem((u, p) -> begin
                                   r2 = u[1]^2 + u[2]^2
                                   [(r2 - p) * u[1] - 0.5 * u[2],
                                    (r2 - p) * u[2] + 0.5 * u[1]]
                               end)
        ref = [1.0, 0.0]
        freezer = SymmetryFreezer((PhaseRotation(),), ref;
                                  generators = (gen_rot,))
        prob_frozen = freeze_symmetry(prob_sym, freezer)
        S_mat = symmetry_slice_matrix(prob_frozen, [1.0, 0.0, 0.5], 1.0)
        @test size(S_mat) == (1, 1)
        # Augmented state is [x, y, σ] with initial [1.0, 0.0, 0.5] at p = 1.0.
        @test norm(evaluate_residual(prob_frozen, [1.0, 0.0, 0.5], 1.0), Inf) < 1e-14
        br_sym = continue_branch(prob_frozen, [1.0, 0.0, 0.5], 1.0,
                                 PALC(step = 0.2, max_step = 0.4, max_steps = 12, direction = 1))
        @test length(br_sym) >= 6
        for pt in br_sym
            u_phys, σs, _ = unpack_staged_state(prob_frozen, pt.state)
            @test abs(u_phys[2]) < 1e-12
            @test isapprox(u_phys[1]^2, pt.parameter; atol = 1e-11)
            @test isapprox(σs[1], 0.5; atol = 1e-11)
        end

        # Test update_symmetry_reference
        prob_frozen2 = update_symmetry_reference(prob_frozen, [2.0, 0.0, 0.5]; p = 1.0)
        @test prob_frozen2.symmetry_freezer.reference == [2.0, 0.0]

        # Hamiltonian unfolding (Muñoz-Almaraz et al. 2003):
        # Conservative system with conserved quantity I(u) = (u1^2 + u2^2)/2, ∇I = [u1, u2].
        # Vector field F(u, p) = [-u2, u1] * (u1^2 + u2^2 - p) satisfies <F, ∇I> = 0 identically!
        # Let's test a genuinely degenerate Hamiltonian equilibrium:
        # F(u, p) = [u2 * (u1^2 + u2^2 - p), -u1 * (u1^2 + u2^2 - p)] has <F, ∇I> = 0.
        # Add unfolding α ∇I(u) AND a transverse phase condition so we get a 1D family (u1, u2, α) vs p!
        # Wait: F has rank 1 (it is parallel to [-u2, u1]), so fixing u2 = 0 (1 equation) + F + α ∇I = 0 (2 eqs)
        # gives 3 equations in (u1, u2, α, p) = 4 unknowns -> 1D branch with α ≡ 0!
        prob_ham = ZeroProblem((u, p) -> [u[2] * (u[1]^2 + u[2]^2 - p),
                                          -u[1] * (u[1]^2 + u[2]^2 - p)])
        prob_ham = add_monitor(prob_ham, MonitorFunction(:phase, (u, p) -> u[2];
                                                         active = false, target = 0.0))
        unf = HamiltonianUnfolding(((u, p) -> [u[1], u[2]],);
                                   invariants = ((u, p) -> 0.5 * (u[1]^2 + u[2]^2),),
                                   names = (:energy,))
        prob_unf = unfold_hamiltonian(prob_ham, unf)
        @test problem_dimension(prob_unf, [1.0, 0.0, 0.0], 1.0).expected_dimension == 1
        br_unf = continue_branch(prob_unf, [1.0, 0.0, 0.0], 1.0,
                                 PALC(step = 0.2, max_step = 0.4, max_steps = 12, direction = 1))
        @test length(br_unf) >= 6
        for pt in br_unf
            u_phys, _, αs = unpack_staged_state(prob_unf, pt.state)
            @test abs(αs[1]) < 1e-12
            @test abs(u_phys[2]) < 1e-12
            @test isapprox(u_phys[1]^2, pt.parameter; atol = 1e-11)
        end
    end

    @testset "WaterWaveBase problem_factory bridge and energy_momentum_ratio" begin
        # Minimal custom AbstractWaveProblem subtype verifying the WaterWaveBase contract!
        struct DummyWaveProblem <: AbstractWaveProblem{1, Float64}
            c::Float64
        end
        WaterWaveBase.residual(wp::DummyWaveProblem, u) = [u[1]^2 - wp.c]
        WaterWaveBase.jacobian_action(wp::DummyWaveProblem, u, v) = [2u[1] * v[1]]
        WaterWaveBase.adjoint_action(wp::DummyWaveProblem, u, w) = [2u[1] * w[1]]

        # Take E = (1/2) c^2 = (1/2) u^4 and I = c = u^2 -> dE/dc = c, dI/dc = 1 -> dE/dI = c identically!
        prob_em = ZeroProblem(; problem_factory = c -> DummyWaveProblem(Float64(c)))
        prob_em = add_monitor(prob_em, MonitorFunction(:energy, (u, c) -> 0.5 * u[1]^4))
        prob_em = add_monitor(prob_em, MonitorFunction(:momentum, (u, c) -> u[1]^2))
        br_em = continue_branch(prob_em, [1.0], 1.0,
                                PALC(step = 0.08, max_step = 0.1, max_steps = 20, direction = 1))
        em = energy_momentum_ratio(br_em)
        c_vals = parameters(br_em)
        @test maximum(abs.(em.dEdI .- c_vals)) < 1e-3

        # Test turning_points on a parabola monitor u^2 - p = 0 with monitor f(u, p) = -u^2 + 2u (max at u = 1)
        prob_tp = ZeroProblem((u, p) -> [u[1] - p];
                              jacobian = (u, p) -> (reshape([1.0], 1, 1), [-1.0]))
        prob_tp = add_monitor(prob_tp, MonitorFunction(:height, (u, p) -> -(u[1] - 1.0)^2 + 1.0))
        br_tp = continue_branch(prob_tp, [0.0], 0.0,
                                PALC(step = 0.15, max_step = 0.15, max_steps = 20, direction = 1))
        tps = turning_points(br_tp, :height)
        @test length(tps) == 1
        @test tps[1].kind == :maximum
        @test isapprox(tps[1].parameter, 1.0; atol = 1e-6)
        @test isapprox(tps[1].value, 1.0; atol = 1e-6)
    end
end
