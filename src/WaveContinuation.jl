# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)

"""
    WaveContinuation

One-parameter algebraic numerical continuation, fold and simple branch-point
detection and location, branch switching, high-order asymptotic-numerical
method (ANM) continuation with simultaneous vector Padé approximants,
continuous symmetry freezing, Hamiltonian unfolding, and deflated continuation
for steady nonlinear water-wave and partial differential equation problems.

Every continuation problem is written as a residual map `Φ(u, p) = 0` inside
[`ZeroProblem`](@ref) (either from plain Julia callbacks or via a
`WaterWaveBase.AbstractWaveProblem` factory), composed in stages with
[`MonitorFunction`](@ref), [`SymmetryFreezer`](@ref), and
[`HamiltonianUnfolding`](@ref) following [Dankowicz and Schilder (2013)](@cite:Dankowicz2013),
and traced with [`continue_branch`](@ref) using either predictor-corrector
pseudo-arclength continuation [`PALC`](@ref) ([Keller (1986)](@cite:Keller1986),
[Allgower and Georg (2003)](@cite:Allgower2003)) or native Taylor-jet
asymptotic-numerical continuation [`ANM`](@ref) ([Cochelin (1994)](@cite:Cochelin1994),
[Elhage-Hussein et al. (2000)](@cite:Elhage-Hussein2000)). Bordered linear
systems use mixed block elimination [`BEMBordered`](@ref)
([Govaerts (1991)](@cite:Govaerts1991), [Govaerts (2000)](@cite:Govaerts2000))
or matrix-free [`KrylovBordered`](@ref) ([Saad and Schultz (1986)](@cite:Saad1986)),
and disconnected solution sheets are discovered with [`deflated_continuation`](@ref)
([Farrell et al. (2015)](@cite:Farrell2015), [Farrell et al. (2016)](@cite:Farrell2016)).

All numerical routines preserve the floating-point precision of the supplied
state and parameter (`Float32`, `Float64`, `Double64`, and `BigFloat`).

```jldoctest
julia> using WaveContinuation

julia> prob = ZeroProblem((u, p) -> [u[1]^2 - p];
                          jacobian = (u, p) -> (reshape([2u[1]], 1, 1), [-1.0]));

julia> br = continue_branch(prob, [1.0], 1.0,
                            PALC(; step = 0.25, max_steps = 20, direction = -1));

julia> length(folds(br)) == 1 && abs(only(folds(br)).point.parameter) < 1e-11
true
```
"""
module WaveContinuation

using LinearAlgebra: I, UpperTriangular, dot, eigvals, issuccess,
                     logabsdet, lu, mul!, norm, opnorm, svd, transpose
using WaterWaveBase: ContinuousSymmetry, DiscreteSymmetry,
                     PrecisionPolicy, accumulator_precision, assess_precision,
                     symmetry_dimension, unit_roundoff
import WaterWaveBase

export AbstractContinuationMetric, EuclideanMetric, WeightedMetric,
       metric_dot, metric_norm,
       MonitorFunction, SymmetryFreezer, HamiltonianUnfolding, ZeroProblem,
       add_monitor, fix_monitor, activate_monitor,
       freeze_symmetry, unfold_hamiltonian, glue_problems,
       problem_dimension, unpack_staged_state,
       BranchPoint, SpecialPoint, WaveBranch,
       states, parameters, monitor_values, special_points, folds, branch_points,
       AbstractBorderedSolver, DirectBordered, BEDBordered, BECBordered,
       BEMBordered, KrylovBordered, TwoLevelBorderedPreconditioner,
       BorderedSolveResult, BorderedFactorization,
       factorize_bordered, bordered_solve, singular_core_solve,
       rigal_gaches_error,
       ContinuationJet, jet_coeff, evaluate_taylor_jet,
       evaluate_residual, evaluate_jacobian, evaluate_jvp, evaluate_adjoint,
       evaluate_second_derivative, evaluate_monitors, evaluate_monitor_derivative,
       symmetry_slice_matrix, update_symmetry_reference,
       branch_derivative, turning_points, energy_momentum_ratio,
       AbstractCorrector, PseudoArclengthCorrector, MoorePenroseCorrector,
       AbstractStepController, ContentController, AutoController,
       AllgowerGeorgController, CocoAtlasController,
       PALC, continue_branch,
       ANM, ANMArc, pade_roots, vector_pade, evaluate_arc,
       evaluate_arc_derivative, compute_anm_arc, anm_bifurcation_indicator,
       locate_fold, locate_branch_point, branch_directions, switch_branch,
       DeflationOperator, deflation_factor, deflated_residual,
       deflated_newton, deflated_continuation

include("types.jl")
include("bordered.jl")
include("taylor_jet.jl")
include("derivatives.jl")
include("symmetry_unfolding.jl")
include("singularities.jl")
include("palc.jl")
include("anm.jl")
include("deflation.jl")

end
