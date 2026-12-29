# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)
using WaveContinuation

br_trans = ZeroProblem(
    (u, p) -> [u[1] * (u[1] - p)];
    jacobian = (u, p) -> (reshape([2u[1] - p], 1, 1), [-u[1]]),
)
br_triv = continue_branch(
    br_trans, [0.0], -0.6,
    PALC(; step = 0.17, max_step = 0.2, max_steps = 15, direction = 1,
         detect_branch_points = true),
)
br_bp = only(branch_points(br_triv))
br_dirs = branch_directions(br_bp)
@assert br_bp.converged && br_bp.diagnostics.is_simple_bp
@assert abs(br_bp.point.state[1]) < 1e-11 && abs(br_bp.point.parameter) < 1e-11
@assert length(br_dirs.all) == 2 && br_dirs.discriminant > 0
println("Located transcritical BP (u*, p*): ",
        (round(br_bp.point.state[1]; digits = 12),
         round(br_bp.point.parameter; digits = 12)))
println("Projected Hessian discriminant: ",
        round(br_dirs.discriminant; digits = 6))
##
br_sec_plus, br_sec_minus = switch_branch(
    br_trans, br_bp,
    PALC(; step = 0.15, max_step = 0.2, max_steps = 8,
         detect_branch_points = false);
    strategy = :algebraic, step = 0.12, direction = :both,
)
@assert all(pt -> abs(pt.state[1] - pt.parameter) < 1e-10, br_sec_plus)
@assert all(pt -> abs(pt.state[1] - pt.parameter) < 1e-10, br_sec_minus)
@assert br_sec_plus[end].state[1] * br_sec_minus[end].state[1] < 0
println("Switched branch endpoints (u = p): ",
        round(br_sec_plus[end].state[1]; digits = 4), " and ",
        round(br_sec_minus[end].state[1]; digits = 4))
##
br_iso_prob = ZeroProblem(
    (u, p) -> [u[1]^2 + p^2];
    jacobian = (u, p) -> (reshape([2u[1]], 1, 1), [2p]),
)
br_iso_bp = locate_branch_point(br_iso_prob, [0.05], 0.05)
@assert br_iso_bp.converged && !br_iso_bp.diagnostics.is_simple_bp
@assert br_iso_bp.diagnostics.discriminant < 0
br_switch_refused = try
    switch_branch(br_iso_prob, br_iso_bp, PALC(; step = 0.1, max_steps = 3))
    false
catch err
    err isa ArgumentError
end
@assert br_switch_refused
println("Isolated zero u^2 + p^2 = 0 discriminant: ",
        round(br_iso_bp.diagnostics.discriminant; digits = 4))
println("Simple BP accepted? ", br_iso_bp.diagnostics.is_simple_bp,
        "  switch_branch refused? ", br_switch_refused)
##
br_isola_prob = ZeroProblem(
    (u, p) -> [(u[1] - 0.1p) * ((u[1] - 2.0)^2 + (p - 1.0)^2 - 0.25)],
)
br_plain_palc = continue_branch(
    br_isola_prob, [0.0], 0.0,
    PALC(; step = 0.2, max_step = 0.25, max_steps = 12, direction = 1,
         detect_branch_points = true, parameter_bounds = (-0.1, 1.6)),
)
@assert isempty(branch_points(br_plain_palc))
@assert all(pt -> abs(pt.state[1] - 0.1 * pt.parameter) < 1e-10, br_plain_palc)
br_def_res = deflated_continuation(
    br_isola_prob, [[0.0]], [0.0, 0.4, 0.8, 1.0, 1.2, 1.6];
    max_discoveries = 6, maxiter = 60,
)
br_roots_p1 = sort([s[1] for s in br_def_res.solutions[4]])
@assert br_def_res.counts == [1, 1, 3, 3, 3, 1]
@assert isapprox(br_roots_p1, [0.1, 1.5, 2.5]; atol = 1e-10)
println("Plain PALC branches seen at p = 1.0: 1 (primary only)")
println("Deflated continuation roots at p = 1.0: ",
        round.(br_roots_p1; digits = 6))
##
br_isola_seed = [maximum(br_roots_p1)]
br_isola_loop = continue_branch(
    br_isola_prob, br_isola_seed, 1.0,
    PALC(; step = 0.12, max_step = 0.15, max_steps = 45, direction = 1,
         detect_folds = true),
)
br_isola_folds = sort([sp.point.parameter for sp in folds(br_isola_loop)])
@assert length(br_isola_folds) >= 2
@assert isapprox(br_isola_folds[1], 0.5; atol = 1e-9)
@assert isapprox(br_isola_folds[end], 1.5; atol = 1e-9)
println("PALC traced the discovered isola between folds p = ",
        round(br_isola_folds[1]; digits = 6), " and ",
        round(br_isola_folds[end]; digits = 6))
