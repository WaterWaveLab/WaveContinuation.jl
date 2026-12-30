# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)

using LinearAlgebra
using Test
using WaveContinuation

# Helper: exact cosine collocation matrices on N midpoint nodes x_j = (j - 1/2) π / N
# for even 2π-periodic functions φ(x) = w_0 + ∑_{l=1}^{N-1} w_l cos(l x).
function _cosine_matrices(N::Int)
    x = [(j - 0.5) * π / N for j in 1:N]
    C = [cos((l - 1) * x[j]) for j in 1:N, l in 1:N]
    A = [(l == 1 ? 1.0 : 2.0) * C[j, l] / N for l in 1:N, j in 1:N]
    # First derivative mapped to sine basis on the same nodes: d/dx cos(l x) = -l sin(l x)
    S = [-(l - 1) * sin((l - 1) * x[j]) for j in 1:N, l in 1:N]
    return x, C, A, S
end

# Helper: dealiased cosine Galerkin matrices for M+1 modes (0..M) on Q >= 2M+2 midpoint nodes.
function _galerkin_cosine(M::Int; Q::Int = 2 * M + 4)
    x = [(j - 0.5) * π / Q for j in 1:Q]
    C = [cos(m * x[j]) for j in 1:Q, m in 0:M]
    # Projection P maps physical values on Q nodes to cosine coefficients 0..M:
    # (P f)_0 = mean(f), (P f)_m = (2/Q) ∑ f_j cos(m x_j).
    P = [(m == 0 ? 1.0 : 2.0) * C[j, m + 1] / Q for m in 0:M, j in 1:Q]
    return x, C, P
end

@testset "Water-Wave and PDE Benchmarks (Bratu, Babenko Stokes, Whitham, KdV, BBM, SGN, Solitary Euler)" begin
    @testset "1D Bratu finite-difference fold against 256-bit shooting targets (PALC vs ANM)" begin
        targets = [
            (16, 3.506681116784880, 1.185536815797502),
            (32, 3.512044932444149, 1.186516441395740),
            (64, 3.513384373232522, 1.186760775494542),
        ]
        for (Nsub, λ_target, u_mid_target) in targets
            n = Nsub - 1
            N2 = Float64(Nsub)^2
            function bratu_res(u, p)
                r = similar(u)
                for i in 1:n
                    ul = i == 1 ? zero(eltype(u)) : u[i - 1]
                    ur = i == n ? zero(eltype(u)) : u[i + 1]
                    r[i] = N2 * (ul - 2 * u[i] + ur) + p * exp(u[i])
                end
                return r
            end
            function bratu_jac(u, p)
                A = zeros(Float64, n, n)
                b = Vector{Float64}(undef, n)
                for i in 1:n
                    eu = exp(u[i])
                    b[i] = eu
                    A[i, i] = -2 * N2 + p * eu
                    if i > 1
                        A[i, i - 1] = N2
                    end
                    if i < n
                        A[i, i + 1] = N2
                    end
                end
                return A, b
            end
            prob = ZeroProblem(bratu_res; jacobian = bratu_jac)
            br_palc = continue_branch(prob, zeros(n), 0.0,
                                      PALC(step = 0.25, max_step = 0.5, max_steps = 45,
                                           direction = 1, detect_folds = true,
                                           parameter_bounds = (-0.5, 4.0)))
            lps_palc = folds(br_palc)
            @test length(lps_palc) == 1
            lp = only(lps_palc)
            @test lp.converged
            @test isapprox(lp.point.parameter, λ_target; atol = 1e-10)
            @test isapprox(lp.point.state[div(Nsub, 2)], u_mid_target; atol = 1e-10)

            # Verify ANM on Nsub = 16 and 32 traverses the exact same fold with far fewer factorizations!
            if Nsub <= 32
                br_anm = continue_branch(prob, zeros(n), 0.0,
                                         ANM(order = 16, tol = 1e-6, max_arcs = 14,
                                             direction = 1, parameter_bounds = (-0.5, 4.0)))
                lps_anm = folds(br_anm)
                @test length(lps_anm) == 1
                lp_a = only(lps_anm)
                @test isapprox(lp_a.point.parameter, λ_target; atol = 1e-9)
                @test isapprox(lp_a.point.state[div(Nsub, 2)], u_mid_target; atol = 1e-9)
                # ANM needs far fewer matrix factorizations than PALC!
                @test br_anm.factorizations < br_palc.factorizations
            end
        end
    end

    @testset "Deep-water periodic Babenko Stokes wave: Bernoulli invariance and dE = c dI" begin
        # Period 2π (k = 1), g = 1, conformal even modes m = 0..M.
        # R(y, c) = c^2 K y - y - (1/2) K(y^2) - y K y = 0, K cos(m α) = m cos(m α).
        M = 48
        Q = 2 * M + 4
        x_q, C, P = _galerkin_cosine(M; Q = Q)
        K_diag = Float64[m for m in 0:M]

        function stokes_res(w, c)
            y = C * w
            Ky_hat = K_diag .* w
            Ky = C * Ky_hat
            y2_hat = P * (y .^ 2)
            yKy_hat = P * (y .* Ky)
            return (c^2) .* Ky_hat .- w .- 0.5 .* (K_diag .* y2_hat) .- yKy_hat
        end

        function stokes_jac(w, c)
            y = C * w
            Ky_hat = K_diag .* w
            Ky = C * Ky_hat
            # R_w v = c^2 K v - v - K(y v) - v K y - y K v
            # Matrix columns: C has columns cos(m x_j), KC = C * diag(K_diag)
            KC = C .* transpose(K_diag)
            # K(y * v): row m gets m * (P * diag(y) * C)[m, :]
            PyC = P * (y .* C)
            PKyC = P * (Ky .* C)
            PyKC = P * (y .* KC)
            A = Diagonal((c^2) .* K_diag .- 1.0) .- (K_diag .* PyC) .- PKyC .- PyKC
            b = (2 * c) .* Ky_hat
            return Matrix(A), b
        end

        # Mean impulse I = c ⟨y K y⟩, kinetic T = c I / 2, potential V = (1/2) ⟨y^2 (1 + K y)⟩, E = T + V.
        function stokes_invariants(w, c)
            y = C * w
            Ky = C * (K_diag .* w)
            S = sum(y .* Ky) / Q
            I_val = c * S
            T_val = 0.5 * c * I_val
            V_val = 0.5 * sum((y .^ 2) .* (1.0 .+ Ky)) / Q
            E_val = T_val + V_val
            # Steepness H / L = (y(0) - y(π)) / (2π) = (2 / (2π)) ∑_{m odd} w_m
            H = 2.0 * sum(w[m + 1] for m in 1:2:M)
            return (; I = I_val, E = E_val, steepness = H / (2π))
        end

        # Seed at small amplitude a = 0.05 via 3rd-order Stokes expansion:
        # y ≈ -a^2/2 + a cos(α) + (a^2/2) cos(2α), c ≈ 1 + a^2/2
        a0 = 0.05
        w_seed = zeros(M + 1)
        w_seed[1] = -0.5 * a0^2
        w_seed[2] = a0
        w_seed[3] = 0.5 * a0^2
        c_seed = 1.0 + 0.5 * a0^2

        # Equilibrate at fixed w_1 = a0 (fix mode 1, solve for w_0, w_2..w_M and c).
        prob_seed = ZeroProblem(stokes_res; jacobian = stokes_jac)
        prob_seed = add_monitor(prob_seed, MonitorFunction(:a1, (w, c) -> w[2];
                                                           derivative = (w, c) -> begin
                                                               g = zeros(M + 1); g[2] = 1.0; (g, 0.0)
                                                           end, active = false, target = a0))
        # Quick Newton polish on the fixed-a1 system (square (M+2)×(M+2) in (w, c)):
        for _ in 1:10
            r = vcat(stokes_res(w_seed, c_seed), w_seed[2] - a0)
            norm(r, Inf) < 1e-14 && break
            A, b = stokes_jac(w_seed, c_seed)
            row = zeros(1, M + 2); row[1, 2] = 1.0
            J_eq = vcat(hcat(A, b), row)
            δ = -(J_eq \ r)
            w_seed .+= δ[1:(M + 1)]
            c_seed += δ[M + 2]
        end
        @test norm(stokes_res(w_seed, c_seed), Inf) < 1e-13

        prob = ZeroProblem(stokes_res; jacobian = stokes_jac)
        prob = add_monitor(prob, MonitorFunction(:energy, (w, c) -> stokes_invariants(w, c).E))
        prob = add_monitor(prob, MonitorFunction(:momentum, (w, c) -> stokes_invariants(w, c).I))
        prob = add_monitor(prob, MonitorFunction(:steepness, (w, c) -> stokes_invariants(w, c).steepness;
                                                 event = :boundary, levels = [0.10]))

        # Continue cleanly from small-amplitude Stokes wave (H/L ≈ 0.016) to steepness H/L = 0.10.
        br = continue_branch(prob, w_seed, c_seed,
                             PALC(step = 0.025, min_step = 1e-5, max_step = 0.035,
                                  max_steps = 80, direction = 1, detect_folds = true,
                                  parameter_bounds = (0.99, 1.15)))
        @test br.status == :boundary
        @test length(br) >= 10
        @test isapprox(br[end].monitors.steepness, 0.10; atol = 1e-9)

        # 1. Differential variational identity dE = c dI across the smooth Stokes branch!
        em = energy_momentum_ratio(br; energy_name = :energy, momentum_name = :momentum)
        c_vals = parameters(br)
        # Interior points away from the very first low-amplitude step satisfy dE/dI == c cleanly!
        @test maximum(abs.(em.dEdI[3:(end - 1)] .- c_vals[3:(end - 1)])) < 1e-3

        # 2. Exact Bernoulli invariance c^2 / (x_α^2 + y_α^2) + 2 y = const on the final H/L = 0.10 wave!
        w_fin, c_fin = br[end].state, br[end].parameter
        y_fin = C * w_fin
        Ky_fin = C * (K_diag .* w_fin)
        ya_fin = [sum(-m * w_fin[m + 1] * sin(m * x_q[j]) for m in 1:M) for j in 1:Q]
        xa_fin = 1.0 .+ Ky_fin
        B_vec = (c_fin^2) ./ (xa_fin .^ 2 .+ ya_fin .^ 2) .+ 2.0 .* y_fin
        @test maximum(B_vec) - minimum(B_vec) < 2e-6
        @test isapprox(c_fin, 1.0504; atol = 5e-3)
    end

    @testset "Periodic nonlocal Whitham waves (B = 0 speed minimum and zero-mean c̃ maximum)" begin
        # 2π-periodic Whitham equation: (m - c) w + (3/4) A((C w)^2) = 0, m(k) = √(tanh(k)/k)
        N = 96
        _, C, A_mat, _ = _cosine_matrices(N)
        α = 0.75
        m_vec = [l == 0 ? 1.0 : sqrt(tanh(Float64(l)) / Float64(l)) for l in 0:(N - 1)]
        # Height vector: H = φ(0) - φ(π) = ∑ (1 - (-1)^l) w_l
        h_vec = [isodd(l) ? 2.0 : 0.0 for l in 0:(N - 1)]

        function whitham_res(w, c)
            φ = C * w
            return (m_vec .- c) .* w .+ α .* (A_mat * (φ .^ 2))
        end
        function whitham_jac(w, c)
            φ = C * w
            # Ordinary addition preserves the dense term on Julia 1.14.0-rc2.
            J = Diagonal(m_vec .- c) + (2 * α) * (A_mat * (φ .* C))
            return J, -w
        end

        # Step 1: check exact b = 0.15 small-wave benchmark from spec_anm_waves.md!
        m1, m2 = m_vec[2], m_vec[3]
        v0 = -α / (2 * (1 - m1))
        v2 = α / (2 * (m1 - m2))
        b0 = 0.15
        w_b = zeros(N)
        w_b[1] = b0^2 * v0
        w_b[2] = b0
        w_b[3] = b0^2 * v2
        c_b = m1 + α * (2 * v0 + v2) * b0^2
        # For a linear plus quadratic residual, J(w) w = R(2w)/2 at fixed speed.
        @test first(whitham_jac(w_b, c_b)) * w_b ≈ whitham_res(2w_b, c_b) / 2
        for _ in 1:10
            r = vcat(whitham_res(w_b, c_b), w_b[2] - b0)
            norm(r, Inf) < 1e-14 && break
            J_w, J_c = whitham_jac(w_b, c_b)
            row = zeros(1, N + 1); row[1, 2] = 1.0
            δ = -(vcat(hcat(J_w, J_c), row) \ r)
            w_b .+= δ[1:N]
            c_b += δ[N + 1]
        end
        @test norm(whitham_res(w_b, c_b), Inf) < 1e-14
        @test isapprox(c_b, 0.811092905472; atol = 1e-9)
        @test isapprox(dot(h_vec, w_b), 0.353111014565; atol = 1e-9)
        @test isapprox(c_b - 2 * α * w_b[1], 0.916605228668; atol = 1e-9)

        # Step 2: Continue upward past B = 0 speed minimum (H ≈ 0.6498) and zero-mean speed maximum (H ≈ 0.70)!
        prob = ZeroProblem(whitham_res; jacobian = whitham_jac)
        prob = add_monitor(prob, MonitorFunction(:height, (w, c) -> dot(h_vec, w);
                                                 derivative = (w, c) -> (h_vec, 0.0),
                                                 event = :terminal, levels = [0.72]))
        prob = add_monitor(prob, MonitorFunction(:c_tilde, (w, c) -> c - 2 * α * w[1]))
        prob = add_monitor(prob, MonitorFunction(:V2, (w, c) -> 2 * w[1]^2 + sum(abs2, @view w[2:end])))

        # Starting at b = 0.15, speed decreases initially as amplitude rises -> direction = -1 in c!
        br = continue_branch(prob, w_b, c_b,
                             PALC(step = 0.025, min_step = 1e-5, max_step = 0.04,
                                  max_steps = 120, direction = -1, detect_folds = true))
        lps = folds(br)
        @test length(lps) >= 1
        c_min_lp = first(lps)
        @test isapprox(c_min_lp.point.parameter, 0.76623; atol = 1e-3)
        @test isapprox(c_min_lp.point.monitors.height, 0.6498; atol = 2e-3)

        # Check V2 maximum and zero-mean c̃ maximum occur AFTER the B = 0 speed minimum!
        v2_tps = turning_points(br, :V2)
        ct_tps = turning_points(br, :c_tilde)
        @test !isempty(v2_tps)
        @test !isempty(ct_tps)
        H_V2 = br[first(v2_tps).index_bracket[1]].monitors.height
        H_ct = br[first(ct_tps).index_bracket[1]].monitors.height
        @test isapprox(H_V2, 0.6716; atol = 1.5e-2)
        @test isapprox(H_ct, 0.700; atol = 1.5e-2)
        @test c_min_lp.point.monitors.height < H_V2 < H_ct
    end

    @testset "Exact local solitary wave continuation: KdV, BBM, and Serre-Green-Naghdi" begin
        # 1. KdV on [-L, L] with L = 30, N = 128 even modes: (1 - c) φ + (3/4) φ^2 + (1/6) φ'' = 0
        N = 128
        L = 30.0
        x_pi, C, A_mat, S_pi = _cosine_matrices(N)
        x = x_pi .* (L / π)
        κ = [(l - 1) * π / L for l in 1:N]
        κ2 = κ .^ 2
        S = S_pi .* (π / L)

        prob_kdv = ZeroProblem(
            (w, c) -> (1.0 - c .- κ2 ./ 6.0) .* w .+ 0.75 .* (A_mat * ((C * w) .^ 2));
            jacobian = (w, c) -> (Diagonal(1.0 - c .- κ2 ./ 6.0) + 1.5 * (A_mat * ((C * w) .* C)), -w)
        )
        c0 = 1.15
        A0 = 2 * (c0 - 1)
        β0 = sqrt(0.75 * A0)
        w0_kdv = A_mat * (A0 .* sech.(β0 .* x) .^ 2)
        J_kdv, _ = evaluate_jacobian(prob_kdv, w0_kdv, c0)
        @test J_kdv * w0_kdv ≈ evaluate_residual(prob_kdv, 2w0_kdv, c0) / 2
        br_kdv = continue_branch(prob_kdv, w0_kdv, c0,
                                 ANM(order = 12, tol = 1e-10, max_arcs = 8,
                                     direction = 1, parameter_bounds = (1.05, 1.55)))
        @test br_kdv[end].parameter > 1.4
        for pt in br_kdv
            c_cur = pt.parameter
            A_ex = 2 * (c_cur - 1)
            β_ex = sqrt(0.75 * A_ex)
            φ_num = C * pt.state
            φ_ex = A_ex .* sech.(β_ex .* x) .^ 2
            @test norm(φ_num .- φ_ex, Inf) < 1e-8
        end

        # 2. BBM on wider box L = 60, N = 128 (slower decay β = √((c-1)/(4c))):
        N_b = 128
        L_b = 60.0
        xb_pi, C_b, A_b, _ = _cosine_matrices(N_b)
        x_b = xb_pi .* (L_b / π)
        κ_b = [(l - 1) * π / L_b for l in 1:N_b]
        κ2_b = κ_b .^ 2
        prob_bbm = ZeroProblem(
            (w, c) -> (1.0 - c .- c .* κ2_b) .* w .+ 0.5 .* (A_b * ((C_b * w) .^ 2));
            jacobian = (w, c) -> (Matrix(Diagonal(1.0 - c .- c .* κ2_b) .+ (A_b * ((C_b * w) .* C_b))), -(1.0 .+ κ2_b) .* w)
        )
        c0_b = 1.15
        A0_b = 3 * (c0_b - 1)
        β0_b = sqrt((c0_b - 1) / (4 * c0_b))
        w0_bbm = A_b * (A0_b .* sech.(β0_b .* x_b) .^ 2)
        br_bbm = continue_branch(prob_bbm, w0_bbm, c0_b,
                                 PALC(step = 0.06, max_step = 0.1, max_steps = 12,
                                      direction = 1, parameter_bounds = (1.05, 1.45)))
        @test br_bbm[end].parameter > 1.3
        for pt in br_bbm
            c_cur = pt.parameter
            A_ex = 3 * (c_cur - 1)
            β_ex = sqrt((c_cur - 1) / (4 * c_cur))
            φ_num = C_b * pt.state
            φ_ex = A_ex .* sech.(β_ex .* x_b) .^ 2
            @test norm(φ_num .- φ_ex, Inf) < 1e-8
        end

        # 3. Serre-Green-Naghdi (eliminated velocity form on L = 30, N = 96, exercising division in jet!):
        # R(h, c) = -c^2 (1 - 1/h) + (h^2 - 1)/2 + (c^2 / 3) (h'' - (h')^2 / h) = 0
        # Exact: h = 1 + A sech^2(β x), c^2 = 1 + A, β^2 = 3A / (4(1 + A)).
        function sgn_res(w, c)
            h = C * w
            hp = S * w
            hpp = C * (-κ2 .* w)
            r_phys = -(c^2) .* (1.0 .- inv.(h)) .+ 0.5 .* (h .^ 2 .- 1.0) .+
                     (c^2 / 3.0) .* (hpp .- (hp .^ 2) ./ h)
            return A_mat * r_phys
        end
        prob_sgn = ZeroProblem(sgn_res)
        c0_s = 1.08
        A0_s = c0_s^2 - 1.0
        β0_s = sqrt(3 * A0_s / (4 * (1 + A0_s)))
        w0_sgn = A_mat * (1.0 .+ A0_s .* sech.(β0_s .* x) .^ 2)
        br_sgn = continue_branch(prob_sgn, w0_sgn, c0_s,
                                 ANM(order = 10, tol = 1e-8, max_arcs = 5,
                                     direction = 1, parameter_bounds = (1.02, 1.30)))
        @test br_sgn[end].parameter > 1.18
        for pt in br_sgn
            c_cur = pt.parameter
            A_ex = c_cur^2 - 1.0
            β_ex = sqrt(3 * A_ex / (4 * (1 + A_ex)))
            h_num = C * pt.state
            h_ex = 1.0 .+ A_ex .* sech.(β_ex .* x) .^ 2
            @test norm(h_num .- h_ex, Inf) < 1e-8
        end
    end

    @testset "Solitary Babenko Euler wave: Clamond-Dutykh 2013 F = 1.274236297977903 and dE = F d(I - Γ)" begin
        # Dimensionless depth d = 1, g = 1, dealiased Galerkin C⁻¹ Babenko form on [-L_c, L_c]:
        # C⁻¹ R(η, F) = F^2 η - C⁻¹ η - (1/2) η^2 - C⁻¹(η C η) = 0, C(κ) = κ coth(κ), C(0) = 1.
        M = 140
        Q = 2 * M + 4
        L_c = 14.0
        x_q, C, P = _galerkin_cosine(M; Q = Q)
        α_grid = x_q .* (L_c / π)
        κ = [m * π / L_c for m in 0:M]
        C_op = [m == 0 ? 1.0 : κ[m + 1] / tanh(κ[m + 1]) for m in 0:M]
        C_inv = inv.(C_op)
        dx = 2 * L_c / Q

        function sol_euler_res(w, F)
            η = C * w
            Cη = C * (C_op .* w)
            return (F^2) .* w .- C_inv .* w .- 0.5 .* (P * (η .^ 2)) .- C_inv .* (P * (η .* Cη))
        end
        function sol_euler_jac(w, F)
            η = C * w
            Cη = C * (C_op .* w)
            CC = C .* transpose(C_op)
            J = Diagonal((F^2) .- C_inv) .- (P * (η .* C)) .-
                C_inv .* (P * (Cη .* C)) .- C_inv .* (P * (η .* CC))
            return Matrix(J), (2 * F) .* w
        end
        function sol_euler_inv(w, F)
            η = C * w
            Cη = C * (C_op .* w)
            S = dx * sum(η .* Cη)
            P_s = F * S
            T_val = 0.5 * F * P_s
            V_val = 0.5 * dx * sum((η .^ 2) .* (1.0 .+ Cη))
            crest = sum(w)
            return (; P_s, E = T_val + V_val, crest)
        end

        F0 = 1.14
        q = sqrt(3 * (F0^2 - 1))
        for _ in 1:12
            fq = tan(q) / q - F0^2
            dfq = (q * sec(q)^2 - tan(q)) / q^2
            q -= fq / dfq
        end
        w0 = P * ((F0^2 - 1.0) .* sech.(0.5 .* q .* α_grid) .^ 2)
        for _ in 1:12
            r = sol_euler_res(w0, F0)
            norm(r, Inf) < 1e-13 && break
            J, _ = sol_euler_jac(w0, F0)
            w0 .-= J \ r
        end
        @test norm(sol_euler_res(w0, F0), Inf) < 1e-12

        F_target = 1.274236297977903
        prob_se = ZeroProblem(sol_euler_res; jacobian = sol_euler_jac)
        prob_se = add_monitor(prob_se, MonitorFunction(:energy, (w, F) -> sol_euler_inv(w, F).E))
        prob_se = add_monitor(prob_se, MonitorFunction(:momentum, (w, F) -> sol_euler_inv(w, F).P_s))
        prob_se = add_monitor(prob_se, MonitorFunction(:crest, (w, F) -> sol_euler_inv(w, F).crest))
        prob_se = add_monitor(prob_se, MonitorFunction(:cd2013, (w, F) -> F;
                                                       derivative = (w, F) -> (zeros(M + 1), 1.0),
                                                       event = :special, levels = [F_target]))

        br_se = continue_branch(prob_se, w0, F0,
                                PALC(step = 0.02, max_step = 0.025, max_steps = 60,
                                     direction = 1, parameter_bounds = (1.05, 1.285)))
        cd_pts = [sp for sp in special_points(br_se; kind = :special) if sp.label === :cd2013]
        @test length(cd_pts) == 1
        crest_cd = only(cd_pts).point.monitors.crest
        @test isapprox(crest_cd, 0.6819656673869157; atol = 5e-4)

        # Longuet-Higgins (1974) differential law dE = F d(I - Γ) = F dP_s on interior branch points!
        em_se = energy_momentum_ratio(br_se; energy_name = :energy, momentum_name = :momentum)
        F_vals = parameters(br_se)
        @test maximum(abs.(em_se.dEdI[2:(end - 1)] .- F_vals[2:(end - 1)])) < 1e-3
    end
end
