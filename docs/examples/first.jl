# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)
using WaveContinuation

scurve = ZeroProblem(
    (u, p) -> [u[1]^3 - u[1] - p];
    jacobian = (u, p) -> (reshape([3u[1]^2 - 1], 1, 1), [-1.0]),
)
br = continue_branch(
    scurve, [1.3], 1.3^3 - 1.3,
    ANM(; order = 20, tol = 1e-8, max_arcs = 16, direction = -1,
        parameter_bounds = (-1.5, 1.5)),
)
println((folds = round.(sort([sp.point.parameter for sp in folds(br)]); digits = 6),
         factorizations = br.factorizations))
