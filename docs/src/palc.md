<!-- Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org) -->
# Pseudo-arclength continuation

Follow a solution curve through a turn by measuring progress along its tangent instead of prescribing the next parameter value.

The [fold tutorial](tutorial-folds.md) starts with a cubic whose parameter changes direction twice. The same algorithm follows a temperature profile on a grid. See [palc](@manual) for the tangent equations and the step acceptance tests.

## Leave one degree of freedom

Start with the residual ``\Phi(u,p)``. The staged formulation in [Dankowicz2013](@cite), pp. 23–26 and 42–50, lets you add measurements and constraints separately. An active monitor records a quantity free to vary. Fixing it at a target makes it inactive and adds one equation. For instance, fixing the wave height requires another free unknown if the problem already describes a curve.

For `glue_problems((left, right), (n, m))`, count only the base variables in `n` and `m`. Pack each state together with its symmetry speeds and unfolding coefficients before starting the next state. The two problems share a parameter and retain their phase conditions and fixed monitors.

Check `problem_dimension(prob, u, p).expected_dimension` after changing constraints or coupling problems. A count of one is necessary for a regular curve. Check the rank of the derivative separately.

```@docs
ZeroProblem
MonitorFunction
add_monitor
fix_monitor
activate_monitor
glue_problems
problem_dimension
unpack_staged_state
```

## Decide what happens at a crossing

Use `event = :special` to locate and record a level and continue. Use `:boundary` to locate it and finish there. Choose `:terminal` when a crossing invalidates the segment. The algorithm then stops at the last accepted point without refining the crossing. These choices matter when comparing two algorithms at precisely the same height.

```@docs
evaluate_monitors
evaluate_monitor_derivative
```

## Check the linearization

At a regular point write ``J=[\Phi_u\quad \Phi_p]``. Test an action on a perturbation of both state and parameter. For an adjoint, compare ``w^T(Jv)`` with ``(J^Tw)^T v`` using independent vectors. A second directional derivative distinguishes a simple turn from a flatter contact in the [singularity tests](singularities.md).

```@docs
evaluate_residual
evaluate_jacobian
evaluate_jvp
evaluate_adjoint
evaluate_second_derivative
```

## Set the relative scale of profile and load

Let ``z=(u,p)`` and let ``W`` define the inner product. On a uniform grid of ``N`` intervals, `EuclideanMetric(state_weight = 1/N)` approximates an integral of squared profile changes on the unit interval. Without this weight the same profile change costs more as the grid grows. For nonuniform quadrature use separate weights.

```@docs
AbstractContinuationMetric
EuclideanMetric
WeightedMetric
metric_dot
metric_norm
```

## Choose a plane for Newton correction

Find a unit tangent ``t`` satisfying ``Jt=0`` and ``t^T Wt=1``. Choose its sign for a positive inner product with the preceding tangent. The predictor is ``z_0+ht``. The corrector of [Keller1986](@cite), pp. 66–68, keeps ``t^T W(z-z_0)=h`` fixed during Newton iteration. This plane can cut the branch transversely even where ``\Phi_u`` is singular.

The Moore–Penrose alternative takes a correction of minimum norm in the chosen metric using the current linearization at each iteration. See [Allgower2003](@cite), pp. 19–22. The corrected points can therefore differ even for identical predictors.

```@docs
AbstractCorrector
PseudoArclengthCorrector
MoorePenroseCorrector
```

## Regulate the step

The CONTENT controller counts iterations and the AUTO controller measures Newton corrections, following [Govaerts2000](@cite), pp. 41–42. To respond to both correction size and curvature, use the contraction, distance and angle tests of [Allgower2003](@cite), pp. 45–49. The COCO controller combines a midpoint predictor with an angle test as in [Dankowicz2013](@cite), pp. 328–331.

```@docs
AbstractStepController
ContentController
AutoController
AllgowerGeorgController
CocoAtlasController
```

## Compare work at the same endpoint

For the Bratu problem solve ``u''+\lambda\exp(u)=0`` with zero endpoint values on the unit interval. The exact family in [Boyd2003a](@cite), p. 194, equations (15)–(18), gives ``\lambda=8q^2/\cosh^2(q)``. Differentiation predicts the maximum at ``q\tanh(q)=1``. The first four columns compare the discrete fold with that prediction. The last two count matrix factorizations along the branch.

[bratu_table](@table)

Both runs start from zero, use a tolerance of ``10^{-9}`` and end at ``u(1/2)=2``. On 64 intervals, the initial and maximum pseudo-arclength step of `0.0375` gives [bratuPalcSteps](@number) steps and [bratuPalcFactors](@number) factorizations. The [order 20 polynomial method](anm.md) with endpoint correction takes [bratuAnmArcs](@number) arcs and [bratuAnmFactors](@number) factorizations. The ratio of [bratuFactorRatio](@number) compares factorization counts alone. Evaluating series coefficients also takes time. Download the [individual solutions](@data:bratu_branch) or the [counts and grid errors](@data:bratu_convergence).

```@docs
PALC
continue_branch
```

## Read samples and located events

A `BranchPoint` is one sample on a branch. Keep samples in traversal order because the parameter can occur more than once. Use [`branch_points`](@ref) to find bifurcations and [`folds`](@ref) to find folds.

Each `SpecialPoint` has seven fields. The symbols `kind` and `label` identify the event. The field `point` holds the located sample and `bracket` gives the enclosing pair of sample indices. Check `converged` and `residual` before interpreting `diagnostics`, whose entries depend on the event and the locator.

For example, if `folds(br)` is nonempty, take `pt = first(folds(br)).point`. To check whether the fold is quadratic, call `sp = locate_fold(prob, pt.state, pt.parameter)` and inspect `sp.converged` and `sp.diagnostics.is_quadratic_fold`.

```@docs
BranchPoint
SpecialPoint
WaveBranch
states
parameters
monitor_values
special_points
folds
branch_points
```

## Separate arithmetic error from grid error

To isolate arithmetic, take ``u_2=u_1^2`` and ``p=u_1^2+u_2^2``. The fold is exactly at the origin. Start [`locate_fold`](@ref) at ``(3/25,7/500,3/200)`` with `method = :minimal_bordered` and tolerance `64eps(T)` in each type `T`. The table shows the infinity norm of the two original equations, the absolute error in the load and the Newton iteration count.

[precision_table](@table)

The zero load error in single precision comes with a nonzero residual. Increasing precision can reduce this algebraic error. The Bratu load also requires grid refinement.
