# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)
using WaveContinuation

fold_parabola = ZeroProblem(
    (u, p) -> [u[1]^2 - p];
    jacobian = (u, p) -> (reshape([2u[1]], 1, 1), [-one(eltype(u))]),
)
fold_palc = PALC(; step = 0.2, max_step = 0.3, max_steps = 25,
                 direction = -1, detect_folds = true)
fold_branch = continue_branch(fold_parabola, [1.0], 1.0, fold_palc)
fold_lp = only(folds(fold_branch))
@assert fold_lp.converged && abs(fold_lp.point.parameter) < 1e-12
@assert isapprox(abs(fold_lp.diagnostics.curvature), 2.0; atol = 1e-5)
@assert fold_branch[end].state[1] < -0.5
println("Parabola fold p* = ", round(fold_lp.point.parameter; digits = 12))
println("Measured curvature |p''| = ",
        round(abs(fold_lp.diagnostics.curvature); digits = 6))
println("Endpoints u: ", round(fold_branch[1].state[1]; digits = 3),
        " to ", round(fold_branch[end].state[1]; digits = 3))
##
fold_scurve = ZeroProblem(
    (u, p) -> [u[1]^3 - u[1] - p];
    jacobian = (u, p) -> (reshape([3u[1]^2 - 1], 1, 1), [-1.0]),
)
fold_p_exact = 2 / (3 * sqrt(3))
fold_s_br = continue_branch(
    fold_scurve, [1.3], 1.3^3 - 1.3,
    PALC(; step = 0.12, max_step = 0.25, max_steps = 60, direction = -1,
         corrector = MoorePenroseCorrector(),
         controller = AllgowerGeorgController(),
         parameter_bounds = (-1.5, 1.5)),
)
fold_s_lps = sort([sp.point.parameter for sp in folds(fold_s_br)])
@assert length(fold_s_lps) == 2
@assert isapprox(fold_s_lps[1], -fold_p_exact; atol = 1e-10)
@assert isapprox(fold_s_lps[2], fold_p_exact; atol = 1e-10)
println("S-curve exact folds: +/-", round(fold_p_exact; digits = 10))
println("Computed folds:      ", round.(fold_s_lps; digits = 10))
println("Points / factorizations: ",
        (length(fold_s_br), fold_s_br.factorizations))
##
fold_A32 = Float32[1.0f0 0.0f0; 0.0f0 Float32(2.0^-25)]
fold_v32 = Float32[0.0f0, 1.0f0]
fold_bed = bordered_solve(fold_A32, fold_v32, fold_v32, 1.0f0, fold_v32, 0.0f0;
                          solver = BEDBordered(; check_residual = false))
fold_bec = bordered_solve(fold_A32, fold_v32, fold_v32, 1.0f0, fold_v32, 0.0f0;
                          solver = BECBordered(; check_residual = false))
fold_bem = bordered_solve(fold_A32, fold_v32, fold_v32, 1.0f0, fold_v32, 0.0f0;
                          solver = BEMBordered(; fallback = false))
@assert fold_bed.x[2] == 0.0f0 && fold_bec.x[2] == 0.0f0
@assert fold_bem.converged && fold_bem.x[2] == -1.0f0 && fold_bem.y == 1.0f0
println("Float32 fold system diag(1, 2^-25) with border [0, 1], exact x2 = -1")
println("BED x2 = ", fold_bed.x[2], "  BEC x2 = ", fold_bec.x[2],
        "  BEM x2 = ", fold_bem.x[2])
println("Backward errors (BED vs BEM): ",
        round(fold_bed.backward_error; digits = 4), " vs ",
        round(fold_bem.backward_error; sigdigits = 3))
##
function fold_make_bratu(Nsub::Int)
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
fold_bratu32 = fold_make_bratu(32)
fold_b32 = continue_branch(
    fold_bratu32, zeros(31), 0.0,
    PALC(; step = 0.25, max_step = 0.5, max_steps = 45, direction = 1,
         parameter_bounds = (-0.5, 4.0)),
)
fold_b32_lp = only(folds(fold_b32))
fold_b32_ms = locate_fold(fold_bratu32, fold_b32_lp.point.state,
                          fold_b32_lp.point.parameter; method = :moore_spence)
@assert isapprox(fold_b32_lp.point.parameter, 3.512044932444149; atol = 1e-10)
@assert abs(fold_b32_lp.point.parameter - fold_b32_ms.point.parameter) < 1e-12
println("Bratu N=32 fold (minimal):     ",
        round(fold_b32_lp.point.parameter; digits = 12))
println("Bratu N=32 fold (Moore-Spence):",
        round(fold_b32_ms.point.parameter; digits = 12))
println("Centre crest u(1/2) at fold:   ",
        round(fold_b32_lp.point.state[16]; digits = 12))
##
fold_bratu64 = fold_make_bratu(64)
fold_b64 = continue_branch(
    fold_bratu64, zeros(63), 0.0,
    PALC(; step = 0.25, max_step = 0.5, max_steps = 45, direction = 1,
         parameter_bounds = (-0.5, 4.0)),
)
fold_b64_lp = only(folds(fold_b64))
fold_exact_cont = 3.513830719125161
fold_err32 = abs(fold_b32_lp.point.parameter - fold_exact_cont)
fold_err64 = abs(fold_b64_lp.point.parameter - fold_exact_cont)
fold_ratio = fold_err32 / fold_err64
@assert isapprox(fold_b64_lp.point.parameter, 3.513384373232522; atol = 1e-10)
@assert 3.9 < fold_ratio < 4.1
println("Bratu continuum limit: ", round(fold_exact_cont; digits = 12))
println("Grid error N=32 vs N=64: ",
        round(fold_err32; sigdigits = 4), " vs ",
        round(fold_err64; sigdigits = 4),
        " (ratio = ", round(fold_ratio; digits = 3), ")")
