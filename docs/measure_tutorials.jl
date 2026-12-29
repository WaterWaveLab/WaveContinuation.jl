# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)
# Deterministic CSV data for WaveContinuation tutorial illustrations and animations.
using LinearAlgebra: Diagonal, dot, norm
using Printf
using WaterWaveBase: PhaseRotation
using WaveContinuation

const CREDIT = "# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)"
const DATA_DIR = joinpath(@__DIR__, "data")
mkpath(DATA_DIR)

# 1. Tutorial Folds: S-curve points + Bratu N=32 and N=64 branches & profiles
function measure_folds()
    scurve = ZeroProblem(
        (u, p) -> [u[1]^3 - u[1] - p];
        jacobian = (u, p) -> (reshape([3u[1]^2 - 1], 1, 1), [-1.0]),
    )
    s_br = continue_branch(
        scurve, [1.3], 1.3^3 - 1.3,
        PALC(; step = 0.12, max_step = 0.25, max_steps = 60, direction = -1,
             corrector = MoorePenroseCorrector(),
             controller = AllgowerGeorgController(),
             parameter_bounds = (-1.5, 1.5)),
    )
    open(joinpath(DATA_DIR, "tut_folds_scurve.csv"), "w") do io
        println(io, CREDIT)
        println(io, "idx,u,p,tu,tp")
        for (i, pt) in enumerate(s_br)
            @printf(io, "%d,%.10g,%.10g,%.10g,%.10g\n",
                    i, pt.state[1], pt.parameter, pt.tangent_state[1], pt.tangent_param)
        end
    end

    function make_bratu(Nsub::Int)
        n = Nsub - 1
        N2 = Float64(Nsub)^2
        res = (u, p) -> [N2 * ((i == 1 ? 0.0 : u[i - 1]) - 2u[i] +
                               (i == n ? 0.0 : u[i + 1])) + p * exp(u[i])
                         for i in 1:n]
        jac = (u, p) -> begin
            A = zeros(Float64, n, n)
            b = Vector{Float64}(undef, n)
            for i in 1:n
                eu = exp(u[i])
                b[i] = eu
                A[i, i] = -2 * N2 + p * eu
                i > 1 && (A[i, i - 1] = N2)
                i < n && (A[i, i + 1] = N2)
            end
            return A, b
        end
        return ZeroProblem(res; jacobian = jac)
    end
    b32 = continue_branch(
        make_bratu(32), zeros(31), 0.0,
        PALC(; step = 0.25, max_step = 0.5, max_steps = 45, direction = 1,
             parameter_bounds = (-0.5, 4.0)),
    )
    b64 = continue_branch(
        make_bratu(64), zeros(63), 0.0,
        PALC(; step = 0.25, max_step = 0.5, max_steps = 45, direction = 1,
             parameter_bounds = (-0.5, 4.0)),
    )
    open(joinpath(DATA_DIR, "tut_folds_bratu.csv"), "w") do io
        println(io, CREDIT)
        println(io, "grid,idx,lambda,umid")
        for (i, pt) in enumerate(b32)
            @printf(io, "32,%d,%.10g,%.10g\n", i, pt.parameter, pt.state[16])
        end
        for (i, pt) in enumerate(b64)
            @printf(io, "64,%d,%.10g,%.10g\n", i, pt.parameter, pt.state[32])
        end
    end
    open(joinpath(DATA_DIR, "tut_folds_bratu_profiles.csv"), "w") do io
        println(io, CREDIT)
        println(io, "idx,lambda," * join(["u$j" for j in 0:32], ","))
        for (i, pt) in enumerate(b32)
            vals = vcat(0.0, pt.state, 0.0)
            println(io, i, ",", @sprintf("%.8g", pt.parameter), ",",
                    join([@sprintf("%.7g", v) for v in vals], ","))
        end
    end
end

# 2. Tutorial ANM: ANM arcs vs PALC steps on S-curve, and ANM Bratu arcs
function measure_anm()
    scurve = ZeroProblem(
        (u, p) -> [u[1]^3 - u[1] - p];
        jacobian = (u, p) -> (reshape([3u[1]^2 - 1], 1, 1), [-1.0]),
    )
    anm_br = continue_branch(
        scurve, [1.3], 1.3^3 - 1.3,
        ANM(; order = 20, tol = 1e-8, max_arcs = 16, direction = -1,
            parameter_bounds = (-1.5, 1.5)),
    )
    palc_br = continue_branch(
        scurve, [1.3], 1.3^3 - 1.3,
        PALC(; step = 0.05, max_step = 0.05, max_steps = 150, direction = -1,
             parameter_bounds = (-1.5, 1.5)),
    )
    open(joinpath(DATA_DIR, "tut_anm_race.csv"), "w") do io
        println(io, CREDIT)
        println(io, "method,arc_or_step,sub,u,p,cum_facts")
        for (k, arc) in enumerate(anm_br.arcs)
            for (s_i, a) in enumerate(range(0.0, arc.a_end; length = 12))
                u_v, p_v = evaluate_arc(arc, a)
                @printf(io, "anm,%d,%d,%.10g,%.10g,%d\n", k, s_i, u_v[1], p_v, 2 * k)
            end
        end
        total_steps = length(palc_br) - 1
        for (k, pt) in enumerate(palc_br)
            cf = round(Int, palc_br.factorizations * (k - 1) / max(total_steps, 1))
            @printf(io, "palc,%d,1,%.10g,%.10g,%d\n", k, pt.state[1], pt.parameter, cf)
        end
    end

    function bratu_prob(Nsub::Int)
        n = Nsub - 1
        N2 = Float64(Nsub)^2
        return ZeroProblem((u, p) -> [N2 * ((i == 1 ? 0.0 : u[i - 1]) - 2u[i] +
                                            (i == n ? 0.0 : u[i + 1])) + p * exp(u[i])
                                      for i in 1:n])
    end
    b32_anm = continue_branch(
        bratu_prob(32), zeros(31), 0.0,
        ANM(; order = 16, tol = 1e-7, max_arcs = 14, direction = 1,
            parameter_bounds = (-0.5, 4.0)),
    )
    open(joinpath(DATA_DIR, "tut_anm_bratu.csv"), "w") do io
        println(io, CREDIT)
        println(io, "arc,sub,lambda,umid")
        for (k, arc) in enumerate(b32_anm.arcs)
            for (s_i, a) in enumerate(range(0.0, arc.a_end; length = 10))
                u_v, p_v = evaluate_arc(arc, a)
                @printf(io, "%d,%d,%.10g,%.10g\n", k, s_i, p_v, u_v[16])
            end
        end
    end
    open(joinpath(DATA_DIR, "tut_anm_bratu_coeffs.csv"), "w") do io
        println(io, CREDIT)
        println(io, "order,arc1,arc6,arc10")
        a1, a6, a10 = b32_anm.arcs[1], b32_anm.arcs[min(6, end)], b32_anm.arcs[min(10, end)]
        for k in 1:length(a1.u_coeffs)
            @printf(io, "%d,%.10g,%.10g,%.10g\n",
                    k - 1, max(norm(a1.u_coeffs[k]), 1e-18),
                    max(norm(a6.u_coeffs[k]), 1e-18), max(norm(a10.u_coeffs[k]), 1e-18))
        end
    end
end

# 3. Tutorial Branching: transcritical switch + deflated isola & closed loop
function measure_branching()
    isola_prob = ZeroProblem((u, p) -> [(u[1] - 0.1p) * ((u[1] - 2.0)^2 + (p - 1.0)^2 - 0.25)])
    ps = [0.0, 0.4, 0.8, 1.0, 1.2, 1.6]
    def_res = deflated_continuation(isola_prob, [[0.0]], ps; max_discoveries = 6, maxiter = 60)
    roots_p1 = sort([s[1] for s in def_res.solutions[4]])
    loop_br = continue_branch(
        isola_prob, [maximum(roots_p1)], 1.0,
        PALC(; step = 0.12, max_step = 0.15, max_steps = 45, direction = 1, detect_folds = true),
    )
    open(joinpath(DATA_DIR, "tut_branching_isola.csv"), "w") do io
        println(io, CREDIT)
        println(io, "section,idx,p,u")
        for (i, p) in enumerate(ps)
            for s in sort([r[1] for r in def_res.solutions[i]])
                @printf(io, "deflated,%d,%.8g,%.10g\n", i, p, s)
            end
        end
        for (i, pt) in enumerate(loop_br)
            @printf(io, "loop,%d,%.10g,%.10g\n", i, pt.parameter, pt.state[1])
        end
    end
end

# 4. Tutorial Waves: Whitham 96-mode branch + Babenko-Stokes 56-mode branch & physical profiles
function measure_waves()
    function cosine_ops(N::Int)
        x = [(j - 0.5) * π / N for j in 1:N]
        C = [cos((l - 1) * x[j]) for j in 1:N, l in 1:N]
        A = [(l == 1 ? 1.0 : 2.0) * C[j, l] / N for l in 1:N, j in 1:N]
        return x, C, A
    end
    _, C96, A96 = cosine_ops(96)
    m96 = [l == 0 ? 1.0 : sqrt(tanh(Float64(l)) / Float64(l)) for l in 0:95]
    h96 = [isodd(l) ? 2.0 : 0.0 for l in 0:95]
    w_res(w, c) = (m96 .- c) .* w .+ 0.75 .* (A96 * ((C96 * w) .^ 2))
    w_jac(w, c) = (Matrix(Diagonal(m96 .- c) .+ 1.5 .* (A96 * ((C96 * w) .* C96))), -w)
    m1, m2 = m96[2], m96[3]
    v0, v2 = -0.75 / (2 * (1 - m1)), 0.75 / (m1 - m2)
    w0 = zeros(96); w0[1] = 0.15^2 * v0; w0[2] = 0.15; w0[3] = 0.15^2 * v2
    c0 = m1 + 0.75 * (2 * v0 + v2) * 0.15^2
    for _ in 1:10
        r = vcat(w_res(w0, c0), w0[2] - 0.15)
        norm(r, Inf) < 1e-14 && break
        J, b = w_jac(w0, c0)
        row = zeros(1, 97); row[1, 2] = 1.0
        d = -(vcat(hcat(J, b), row) \ r)
        w0 .+= d[1:96]; c0 += d[97]
    end
    wprob = add_monitor(
        add_monitor(
            add_monitor(
                ZeroProblem(w_res; jacobian = w_jac),
                MonitorFunction(:height, (w, c) -> dot(h96, w);
                                derivative = (w, c) -> (h96, 0.0),
                                event = :terminal, levels = [0.72]),
            ),
            MonitorFunction(:c_tilde, (w, c) -> c - 1.5 * w[1]),
        ),
        MonitorFunction(:V2, (w, c) -> 2 * w[1]^2 + sum(abs2, @view w[2:end])),
    )
    wbr = continue_branch(
        wprob, w0, c0,
        PALC(; step = 0.025, min_step = 1e-5, max_step = 0.04, max_steps = 120,
             direction = -1, detect_folds = true),
    )
    open(joinpath(DATA_DIR, "tut_waves_whitham.csv"), "w") do io
        println(io, CREDIT)
        println(io, "idx,H,c,V2,c_tilde")
        for (i, pt) in enumerate(wbr)
            @printf(io, "%d,%.10g,%.10g,%.10g,%.10g\n",
                    i, pt.monitors.height, pt.parameter, pt.monitors.V2, pt.monitors.c_tilde)
        end
    end

    # Babenko-Stokes deep-water waves (M=56)
    M = 56
    Q = 2 * M + 4
    xq = [(j - 0.5) * π / Q for j in 1:Q]
    Cs = [cos(m * xq[j]) for j in 1:Q, m in 0:M]
    Ps = [(m == 0 ? 1.0 : 2.0) * Cs[j, m + 1] / Q for m in 0:M, j in 1:Q]
    Ks = Float64[m for m in 0:M]
    s_res(w, c) = begin
        y = Cs * w; Kyh = Ks .* w; Ky = Cs * Kyh
        (c^2) .* Kyh .- w .- 0.5 .* (Ks .* (Ps * (y .^ 2))) .- (Ps * (y .* Ky))
    end
    s_jac(w, c) = begin
        y = Cs * w; Kyh = Ks .* w; Ky = Cs * Kyh
        KC = Cs .* transpose(Ks)
        A = Diagonal((c^2) .* Ks .- 1.0) .- (Ks .* (Ps * (y .* Cs))) .-
            (Ps * (Ky .* Cs)) .- (Ps * (y .* KC))
        (Matrix(A), (2 * c) .* Kyh)
    end
    function s_inv(w, c)
        y = Cs * w; Ky = Cs * (Ks .* w)
        I_v = c * sum(y .* Ky) / Q
        E_v = 0.5 * c * I_v + 0.5 * sum((y .^ 2) .* (1.0 .+ Ky)) / Q
        H_v = 2.0 * sum(w[m + 1] for m in 1:2:M)
        return (; E = E_v, I = I_v, s = H_v / (2π))
    end
    a0 = 0.05
    sw0 = zeros(M + 1); sw0[1] = -0.5a0^2; sw0[2] = a0; sw0[3] = 0.5a0^2
    sc0 = 1.0 + 0.5a0^2
    for _ in 1:10
        r = vcat(s_res(sw0, sc0), sw0[2] - a0)
        norm(r, Inf) < 1e-14 && break
        A, b = s_jac(sw0, sc0)
        row = zeros(1, M + 2); row[1, 2] = 1.0
        d = -(vcat(hcat(A, b), row) \ r)
        sw0 .+= d[1:(M + 1)]; sc0 += d[M + 2]
    end
    sprob = add_monitor(
        add_monitor(
            add_monitor(
                ZeroProblem(s_res; jacobian = s_jac),
                MonitorFunction(:energy, (w, c) -> s_inv(w, c).E),
            ),
            MonitorFunction(:momentum, (w, c) -> s_inv(w, c).I),
        ),
        MonitorFunction(:steepness, (w, c) -> s_inv(w, c).s;
                        event = :boundary, levels = [0.095]),
    )
    sbr = continue_branch(
        sprob, sw0, sc0,
        PALC(; step = 0.025, max_step = 0.035, max_steps = 60, direction = 1),
    )
    em = energy_momentum_ratio(sbr)
    open(joinpath(DATA_DIR, "tut_waves_stokes_branch.csv"), "w") do io
        println(io, CREDIT)
        println(io, "idx,steepness,c,E,I,dEdI_err")
        for (i, pt) in enumerate(sbr)
            err = (3 <= i <= length(sbr) - 1) ? abs(em.dEdI[i] - pt.parameter) : NaN
            @printf(io, "%d,%.10g,%.10g,%.10g,%.10g,%.10g\n",
                    i, pt.monitors.steepness, pt.parameter, pt.monitors.energy,
                    pt.monitors.momentum, isfinite(err) ? err : -1.0)
        end
    end
    # Export physical Stokes wave profiles (x_phys, y_phys) for animation along branch
    alpha_grid = collect(range(-π, π; length = 181))
    open(joinpath(DATA_DIR, "tut_waves_stokes_profiles.csv"), "w") do io
        println(io, CREDIT)
        println(io, "idx,steepness,c,alpha,x,y")
        for (i, pt) in enumerate(sbr)
            w = pt.state
            for α in alpha_grid
                y_v = w[1] + sum(w[m + 1] * cos(m * α) for m in 1:M)
                # Conformal horizontal coordinate x(α) = α + H[y](α) = α + Σ w_m sin(m α)
                x_v = α + sum(w[m + 1] * sin(m * α) for m in 1:M)
                @printf(io, "%d,%.8g,%.8g,%.7g,%.7g,%.7g\n",
                        i, pt.monitors.steepness, pt.parameter, α, x_v, y_v)
            end
        end
    end
    # Export final Stokes wave Bernoulli residual and Fourier spectrum
    wfin = sbr[end].state
    cfin = sbr[end].parameter
    yfin = Cs * wfin
    Kyfin = Cs * (Ks .* wfin)
    yafin = [sum(-m * wfin[m + 1] * sin(m * xq[j]) for m in 1:M) for j in 1:Q]
    xafin = 1.0 .+ Kyfin
    Bvec = (cfin^2) ./ (xafin .^ 2 .+ yafin .^ 2) .+ 2.0 .* yfin
    Bmean = sum(Bvec) / length(Bvec)
    open(joinpath(DATA_DIR, "tut_waves_stokes_check.csv"), "w") do io
        println(io, CREDIT)
        println(io, "section,x,val")
        for (j, α) in enumerate(xq)
            @printf(io, "bernoulli,%.8g,%.10g\n", α, Bvec[j] - Bmean)
        end
        for m in 0:M
            @printf(io, "spectrum,%d,%.10g\n", m, max(abs(wfin[m + 1]), 1e-18))
        end
    end
end

measure_folds()
measure_anm()
measure_branching()
measure_waves()
println("Wrote WaveContinuation tutorial datasets cleanly.")
