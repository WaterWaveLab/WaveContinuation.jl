# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)
using LinearAlgebra: Diagonal, dot, norm
using WaterWaveBase: PhaseRotation
using WaveContinuation

wav_rot_prob = ZeroProblem((u, p) -> begin
    r2 = u[1]^2 + u[2]^2
    [(r2 - p) * u[1] - 0.5 * u[2], (r2 - p) * u[2] + 0.5 * u[1]]
end)
wav_freezer = SymmetryFreezer(
    (PhaseRotation(),), [1.0, 0.0];
    generators = (v -> [-v[2], v[1]],),
)
wav_frozen = freeze_symmetry(wav_rot_prob, wav_freezer)
wav_rot_br = continue_branch(
    wav_frozen, [1.0, 0.0, 0.5], 1.0,
    PALC(; step = 0.25, max_step = 0.4, max_steps = 8, direction = 1),
)
wav_last_u, wav_last_c, _ = unpack_staged_state(wav_frozen, wav_rot_br[end].state)
@assert abs(wav_last_u[2]) < 1e-12
@assert isapprox(wav_last_u[1]^2, wav_rot_br[end].parameter; atol = 1e-11)
@assert isapprox(wav_last_c[1], 0.5; atol = 1e-11)
println("Frozen rotating wave speed c = ", round(wav_last_c[1]; digits = 10),
        " at p = ", round(wav_rot_br[end].parameter; digits = 4))
##
wav_ham_raw = add_monitor(
    ZeroProblem((u, p) -> [u[2] * (u[1]^2 + u[2]^2 - p),
                           -u[1] * (u[1]^2 + u[2]^2 - p)]),
    MonitorFunction(:phase, (u, p) -> u[2]; active = false, target = 0.0),
)
wav_unfold = HamiltonianUnfolding(
    ((u, p) -> [u[1], u[2]],);
    invariants = ((u, p) -> 0.5 * (u[1]^2 + u[2]^2),),
    names = (:energy_unf,),
)
wav_ham = unfold_hamiltonian(wav_ham_raw, wav_unfold)
wav_ham_br = continue_branch(
    wav_ham, [1.0, 0.0, 0.0], 1.0,
    PALC(; step = 0.25, max_step = 0.4, max_steps = 8, direction = 1),
)
wav_max_alpha = maximum(abs(unpack_staged_state(wav_ham, pt.state)[3][1])
                        for pt in wav_ham_br)
@assert wav_max_alpha < 1e-12
println("Max conservative unfolding parameter |alpha|: ",
        round(wav_max_alpha; sigdigits = 3))
##
function wav_cosine_ops(N::Int)
    x = [(j - 0.5) * π / N for j in 1:N]
    C = [cos((l - 1) * x[j]) for j in 1:N, l in 1:N]
    A = [(l == 1 ? 1.0 : 2.0) * C[j, l] / N for l in 1:N, j in 1:N]
    return x, C, A
end
wav_x96, wav_C96, wav_A96 = wav_cosine_ops(96)
wav_m96 = [l == 0 ? 1.0 : sqrt(tanh(Float64(l)) / Float64(l)) for l in 0:95]
wav_h96 = [isodd(l) ? 2.0 : 0.0 for l in 0:95]
wav_w_res(w, c) = (wav_m96 .- c) .* w .+ 0.75 .* (wav_A96 * ((wav_C96 * w) .^ 2))
wav_w_jac(w, c) = (Matrix(Diagonal(wav_m96 .- c) .+
                          1.5 .* (wav_A96 * ((wav_C96 * w) .* wav_C96))), -w)
function wav_seed_whitham(b0::Float64)
    m1, m2 = wav_m96[2], wav_m96[3]
    v0, v2 = -0.75 / (2 * (1 - m1)), 0.75 / (2 * (m1 - m2))
    w = zeros(96); w[1] = b0^2 * v0; w[2] = b0; w[3] = b0^2 * v2
    c = m1 + 0.75 * (2 * v0 + v2) * b0^2
    for _ in 1:10
        r = vcat(wav_w_res(w, c), w[2] - b0)
        norm(r, Inf) < 1e-14 && break
        J, b = wav_w_jac(w, c)
        row = zeros(1, 97); row[1, 2] = 1.0
        d = -(vcat(hcat(J, b), row) \ r)
        w .+= d[1:96]; c += d[97]
    end
    return w, c
end
wav_w0, wav_c0 = wav_seed_whitham(0.15)
wav_wprob = add_monitor(
    add_monitor(
        add_monitor(
            ZeroProblem(wav_w_res; jacobian = wav_w_jac),
            MonitorFunction(:height, (w, c) -> dot(wav_h96, w);
                            derivative = (w, c) -> (wav_h96, 0.0),
                            event = :terminal, levels = [0.72]),
        ),
        MonitorFunction(:c_tilde, (w, c) -> c - 1.5 * w[1]),
    ),
    MonitorFunction(:V2, (w, c) -> 2 * w[1]^2 + sum(abs2, @view w[2:end])),
)
wav_wbr = continue_branch(
    wav_wprob, wav_w0, wav_c0,
    PALC(; step = 0.025, min_step = 1e-5, max_step = 0.04, max_steps = 120,
         direction = -1, detect_folds = true),
)
wav_cmin = first(folds(wav_wbr))
wav_v2tp = first(turning_points(wav_wbr, :V2))
wav_cttp = first(turning_points(wav_wbr, :c_tilde))
wav_H_cmin = wav_cmin.point.monitors.height
wav_H_v2 = wav_wbr[wav_v2tp.index_bracket[1]].monitors.height
wav_H_ct = wav_wbr[wav_cttp.index_bracket[1]].monitors.height
@assert isapprox(wav_cmin.point.parameter, 0.76623; atol = 2e-3)
@assert wav_H_cmin < wav_H_v2 < wav_H_ct
println("Whitham B=0 speed min: H = ", round(wav_H_cmin; digits = 4),
        ", c = ", round(wav_cmin.point.parameter; digits = 5))
println("Whitham max V2 height: H = ", round(wav_H_v2; digits = 4),
        ", zero-mean max c_tilde height: H = ", round(wav_H_ct; digits = 4))
##
wav_M = 56
wav_Q = 2 * wav_M + 4
wav_xq = [(j - 0.5) * π / wav_Q for j in 1:wav_Q]
wav_Cs = [cos(m * wav_xq[j]) for j in 1:wav_Q, m in 0:wav_M]
wav_Ps = [(m == 0 ? 1.0 : 2.0) * wav_Cs[j, m + 1] / wav_Q
          for m in 0:wav_M, j in 1:wav_Q]
wav_Ks = Float64[m for m in 0:wav_M]
wav_s_res(w, c) = begin
    y = wav_Cs * w; Kyh = wav_Ks .* w; Ky = wav_Cs * Kyh
    (c^2) .* Kyh .- w .- 0.5 .* (wav_Ks .* (wav_Ps * (y .^ 2))) .-
        (wav_Ps * (y .* Ky))
end
wav_s_jac(w, c) = begin
    y = wav_Cs * w; Kyh = wav_Ks .* w; Ky = wav_Cs * Kyh
    KC = wav_Cs .* transpose(wav_Ks)
    A = Diagonal((c^2) .* wav_Ks .- 1.0) .- (wav_Ks .* (wav_Ps * (y .* wav_Cs))) .-
        (wav_Ps * (Ky .* wav_Cs)) .- (wav_Ps * (y .* KC))
    (Matrix(A), (2 * c) .* Kyh)
end
function wav_s_inv(w, c)
    y = wav_Cs * w; Ky = wav_Cs * (wav_Ks .* w)
    I_v = c * sum(y .* Ky) / wav_Q
    E_v = 0.5 * c * I_v + 0.5 * sum((y .^ 2) .* (1.0 .+ Ky)) / wav_Q
    H_v = 2.0 * sum(w[m + 1] for m in 1:2:wav_M)
    return (; E = E_v, I = I_v, s = H_v / (2π))
end
function wav_seed_stokes(a0::Float64)
    w = zeros(wav_M + 1); w[1] = -0.5a0^2; w[2] = a0; w[3] = 0.5a0^2
    c = 1.0 + 0.5a0^2
    for _ in 1:10
        r = vcat(wav_s_res(w, c), w[2] - a0)
        norm(r, Inf) < 1e-14 && break
        A, b = wav_s_jac(w, c)
        row = zeros(1, wav_M + 2); row[1, 2] = 1.0
        d = -(vcat(hcat(A, b), row) \ r)
        w .+= d[1:(wav_M + 1)]; c += d[wav_M + 2]
    end
    return w, c
end
wav_sw0, wav_sc0 = wav_seed_stokes(0.05)
wav_sprob = add_monitor(
    add_monitor(
        add_monitor(
            ZeroProblem(wav_s_res; jacobian = wav_s_jac),
            MonitorFunction(:energy, (w, c) -> wav_s_inv(w, c).E),
        ),
        MonitorFunction(:momentum, (w, c) -> wav_s_inv(w, c).I),
    ),
    MonitorFunction(:steepness, (w, c) -> wav_s_inv(w, c).s;
                    event = :boundary, levels = [0.095]),
)
wav_sbr = continue_branch(
    wav_sprob, wav_sw0, wav_sc0,
    PALC(; step = 0.025, max_step = 0.035, max_steps = 60, direction = 1),
)
wav_em = energy_momentum_ratio(wav_sbr)
wav_em_err = maximum(abs.(wav_em.dEdI[3:(end - 1)] .-
                          parameters(wav_sbr)[3:(end - 1)]))
@assert wav_em_err < 1e-3
println("Stokes H/L = ", round(wav_sbr[end].monitors.steepness; digits = 4),
        ", c = ", round(wav_sbr[end].parameter; digits = 6))
println("Max |dE/dI - c| along branch: ", round(wav_em_err; sigdigits = 3))
##
wav_yfin = wav_Cs * wav_sbr[end].state
wav_Kyfin = wav_Cs * (wav_Ks .* wav_sbr[end].state)
wav_yafin = [sum(-m * wav_sbr[end].state[m + 1] * sin(m * wav_xq[j])
                 for m in 1:wav_M) for j in 1:wav_Q]
wav_xafin = 1.0 .+ wav_Kyfin
wav_Bvec = (wav_sbr[end].parameter^2) ./ (wav_xafin .^ 2 .+ wav_yafin .^ 2) .+
           2.0 .* wav_yfin
wav_Bspread = maximum(wav_Bvec) - minimum(wav_Bvec)
wav_tail = abs(wav_sbr[end].state[end])
@assert wav_Bspread < 1e-7 && wav_tail < 1e-9
println("Final Stokes Bernoulli spread: ", round(wav_Bspread; sigdigits = 3))
println("Highest retained mode |w_M|:   ", round(wav_tail; sigdigits = 3))
