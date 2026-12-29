<!-- Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org) -->
# Tutorial on crossing a fold

Decide whether an apparent end of a solution family comes from a turn in the parameter, loss of precision in a linear solve or an underresolved grid.

Start Julia as in [the first example](index.md). Run the five parts of `docs/examples/tut_folds.jl` in order in one session. Only `WaveContinuation` is needed. The variables are dimensionless. See [tutorial-folds](@manual) for the derivation and the numerical checks.

## Predict the turn on a parabola

Start at ``(u,p)=(1,1)`` on ``p=u^2`` and decrease the load. At the origin the derivative with respect to the state vanishes. A step to negative load would have no real solution. The tangent there points along the state axis, so a step of length ``h`` in that direction reaches the plane ``u=-h``. The new load must be ``h^2``.

[tut_folds-1](@example)

[Left: pseudo-arclength tangent step and orthogonal correction plane rounding the quadratic fold of p = u². Right: adaptive Moore–Penrose continuation tracing both folds of the cubic S-curve.](@drawing:tut_folds_geometry)

The endpoint has negative state. This checks that the computation went through the turn. At the origin the Euclidean unit tangent has state component of magnitude one, so differentiating the parabola twice gives ``p''=2`` with respect to arclength. The curvature test distinguishes this quadratic turn from a flat stationary point. See [Keller1986](@cite), pp. 66–70, for the continuation plane.

## Cross two turns with a moving correction plane

For ``p=u^3-u``, predict the loads at ``u=\pm 1/\sqrt{3}``. Starting on the right, the first turn is a minimum and the second a maximum. Keep the initial orientation as the load reverses.

[tut_folds-2](@example)

[Animated Moore–Penrose traversal around both folds of the cubic S-curve alongside the one-dimensional Bratu profile u(x) crossing its critical fold at λ_c = 3.512 onto the upper unstable arm.](@animation:tut_folds_anim)

The Moore–Penrose correction removes the component along the current tangent at each iteration. The controller also measures the change in tangent direction. The computed loads test the geometry independently of the spacing of the points. See [Allgower2003](@cite), pp. 19–22 and 45–49.

## Lose a component in single precision

The next system reduces to ``\epsilon x_2+y=1`` and ``x_2+y=0`` with ``\epsilon=2^{-25}``. The exact state is ``x_2=-1/(1-\epsilon)`` and the multiplier is ``y=1/(1-\epsilon)``. The printed value `-1` is the correctly rounded `Float32` state.

[tut_folds-3](@example)

Rounding the multiplier to one makes the subtraction ``1-y`` vanish. Doolittle elimination then divides zero by the small pivot. Crout elimination subtracts two large equal rounded values. Both lose the state. The code disables their acceptance checks to expose the answers. Mixed elimination uses the unsatisfied second row to recover the missing component, with fallback disabled. Compare the backward errors and see [Govaerts2000](@cite), pp. 63–66, and [bordered solves](bordered.md).

## Locate the same load in two ways

Now solve ``u''+\lambda\exp(u)=0`` on the unit interval with zero endpoint values. On 32 equal intervals there are 31 interior unknowns. The centred second difference gives a tridiagonal state derivative and the load column is ``\exp(u)``. Follow the branch from zero load and refine the turn with two different defining systems.

[tut_folds-4](@example)

[Left: Float32 state and backward errors at a near-singular fold pivot showing complete loss of digits in Doolittle and Crout elimination and machine-precision recovery in mixed elimination BEM. Right: Bratu fold branches on 32 and 64 intervals converging at second order to Boyd's continuum limit.](@drawing:tut_folds_bratu_bem)

The minimal system adds one scalar singularity test. The formulation of [Moore1980](@cite) also solves for a normalized null vector. Agreement checks the location on this grid. Both methods still use the same approximation to the second derivative.

## Separate grid error from solver error

The solution in [Boyd2003a](@cite), p. 194, Eqs. (15)–(18), gives ``\lambda=8q^2/\cosh^2(q)`` after rescaling the interval to unit length. Differentiating gives the maximum at ``q\tanh q=1``. Predict a fourfold error reduction when halving the mesh width for a second-order difference.

[tut_folds-5](@example)

The error ratio is close to four. To check another discretization, keep the domain, boundary conditions and units fixed. Tighten the nonlinear tolerance on one grid, then refine the grid and compare the same physical load. The [four-grid comparison](palc.md) includes the centre value and the work of each method. Continue with [the tutorial on Taylor arcs](tutorial-anm.md).
