# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)
using LinearAlgebra: norm
using WaveContinuation

anm_fold_prob = ZeroProblem(
    (u, p) -> [u[1]^2 - p];
    jacobian = (u, p) -> (reshape([2u[1]], 1, 1), [-1.0]),
)
anm_arc0 = compute_anm_arc(anm_fold_prob, [0.5], 0.25,
                           [1 / sqrt(2)], 1 / sqrt(2),
                           ANM(; order = 16, tol = 1e-10))
anm_u_end, anm_p_end = evaluate_arc(anm_arc0, anm_arc0.a_end)
anm_res_end = norm(evaluate_residual(anm_fold_prob, anm_u_end, anm_p_end), Inf)
@assert anm_res_end < 1e-10
println("Single ANM arc length: ", round(anm_arc0.a_end; digits = 6))
println("Residual at arc end:   ", round(anm_res_end; sigdigits = 3))
println("Used Pade extension:   ", anm_arc0.use_pade)
##
anm_scurve = ZeroProblem(
    (u, p) -> [u[1]^3 - u[1] - p];
    jacobian = (u, p) -> (reshape([3u[1]^2 - 1], 1, 1), [-1.0]),
)
anm_br_s = continue_branch(
    anm_scurve, [1.3], 1.3^3 - 1.3,
    ANM(; order = 20, tol = 1e-8, max_arcs = 16, direction = -1,
        parameter_bounds = (-1.5, 1.5)),
)
anm_palc_s = continue_branch(
    anm_scurve, [1.3], 1.3^3 - 1.3,
    PALC(; step = 0.05, max_step = 0.05, max_steps = 150, direction = -1,
         parameter_bounds = (-1.5, 1.5)),
)
@assert length(folds(anm_br_s)) == 2
@assert anm_br_s.factorizations < anm_palc_s.factorizations / 4
println("S-curve ANM arcs / factorizations:  ",
        (length(anm_br_s.arcs), anm_br_s.factorizations))
println("S-curve PALC steps / factorizations:",
        (length(anm_palc_s) - 1, anm_palc_s.factorizations))
##
anm_geom_u = [
    [0.0, 0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0, 0.0],
    [1.0, 1.0, 0.0, 0.0],
    [1.0, 1.0, 1.0, 0.0],
    [1.0, 1.0, 1.0, 1.0],
    [1.0, 1.0, 1.0, 1.0],
]
anm_geom_p = zeros(6)
anm_vp = vector_pade(anm_geom_u, anm_geom_p)
anm_poles = pade_roots(anm_vp.d)
anm_real_poles = [real(r) for r in anm_poles if abs(imag(r)) < 1e-8]
@assert anm_vp.valid
@assert any(r -> isapprox(r, 1.0; atol = 1e-10), anm_real_poles)
@assert isapprox(anm_vp.first_real_pole, 1.0; atol = 1e-10)
anm_taylor_09 = sum(0.9^k for k in 1:5)
anm_exact_09 = 0.9 / (1.0 - 0.9)
anm_d09 = sum(anm_vp.d[j + 1] * 0.9^j for j in 0:(length(anm_vp.d) - 1))
anm_num09 = sum(0.9^k * sum(anm_vp.d[j + 1] * anm_geom_u[k - j + 1][1]
                            for j in 0:min(k - 1, length(anm_vp.d) - 1))
                for k in 1:(anm_vp.order - 1))
anm_pade_09 = anm_num09 / anm_d09
@assert abs(anm_taylor_09 - anm_exact_09) > 5.0
@assert abs(anm_pade_09 - anm_exact_09) < 1e-10
println("Detected nearest real Pade pole: ",
        round(anm_vp.first_real_pole; digits = 10))
println("At a = 0.9 (exact = 9.0): Taylor = ",
        round(anm_taylor_09; digits = 4), ", Pade = ",
        round(anm_pade_09; digits = 10))
##
anm_v_arc = compute_anm_arc(anm_fold_prob, [0.1], 0.01,
                            [-1 / sqrt(1.04)], -0.2 / sqrt(1.04),
                            ANM(; order = 12, tol = 1e-8))
anm_ind = anm_bifurcation_indicator(anm_fold_prob, anm_v_arc, [1.0]; order = 10)
anm_a_fold = only(anm_ind.zeros_in_arc)
anm_uf, anm_pf = evaluate_arc(anm_v_arc, anm_a_fold)
@assert isapprox(anm_ind.mu_coeffs[1], 1.0; atol = 1e-12)
@assert isapprox(anm_ind.mu_coeffs[2], anm_v_arc.u_coeffs[2][1] / 0.1; atol = 1e-12)
@assert abs(anm_uf[1]) < 1e-9 && abs(anm_pf) < 1e-9
println("Corrected Vannucci indicator mu_0, mu_1 = ",
        round.(anm_ind.mu_coeffs[1:2]; digits = 6))
println("Zero a* = ", round(anm_a_fold; digits = 6),
        ", giving fold (u*, p*) = ",
        (round(anm_uf[1]; digits = 10), round(anm_pf; digits = 10)))
##
function anm_bratu_prob(Nsub::Int)
    n = Nsub - 1
    N2 = Float64(Nsub)^2
    return ZeroProblem(
        (u, p) -> [N2 * ((i == 1 ? 0.0 : u[i - 1]) - 2u[i] +
                         (i == n ? 0.0 : u[i + 1])) + p * exp(u[i])
                   for i in 1:n],
    )
end
anm_b32 = anm_bratu_prob(32)
anm_b32_run = continue_branch(
    anm_b32, zeros(31), 0.0,
    ANM(; order = 16, tol = 1e-7, max_arcs = 14, direction = 1,
        parameter_bounds = (-0.5, 4.0)),
)
anm_b32_lp = only(folds(anm_b32_run))
@assert isapprox(anm_b32_lp.point.parameter, 3.512044932444149; atol = 1e-9)
println("Non-polynomial Bratu N=32 fold via native jet AD: ",
        round(anm_b32_lp.point.parameter; digits = 12))
println("ANM arcs / factorizations (no manual recasting): ",
        (length(anm_b32_run.arcs), anm_b32_run.factorizations))
