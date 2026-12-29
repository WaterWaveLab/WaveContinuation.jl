<!-- Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org) -->
# Tutorial on choosing the length of a Taylor arc

Decide how far a Taylor polynomial can follow a solution branch and when a common Padé denominator gives a reliable extension.

Start Julia as in [the first example](index.md) and run all five parts of `docs/examples/tut_anm.jl` in the same session. The program uses `WaveContinuation` and the standard library `LinearAlgebra`. All variables are dimensionless. See [tutorial-anm](@manual) for the printed example.

## Predict the tangent coordinate

Take ``p=u^2`` at ``(u,p)=(1/2,1/4)``. Since the slope is one, the increasing unit tangent is ``(1,1)/\sqrt{2}``. A displacement ``d`` in state gives a load change ``d+d^2``. Projecting both changes on the tangent gives ``a=(2d+d^2)/\sqrt{2}``. Even this parabola needs a series when expressed in the projection coordinate.

[tut_anm-1](@example)

The reported arc length is the endpoint coordinate `a_end`. Check it by inserting the returned state and load in the original equation. The flag `use_pade` says which representation supplied the answer. A polynomial that passes the residual test is a useful outcome on its own.

## Count factorizations across two folds

Follow the cubic ``p=u^3-u`` with both methods. The asymptotic numerical method of [Cochelin1994](@cite) reuses a matrix factorization across coefficient orders. The pseudo-arclength method of [Keller1986](@cite) corrects successive predictions by Newton iteration. Predict which count is more sensitive to reducing the step limit.

[tut_anm-2](@example)

[Animated comparison on the cubic S-curve showing order-20 asymptotic numerical continuation sweeping across both folds in 16 arcs (32 factorizations) against fixed-cap pseudo-arclength continuation needing 103 steps (329 factorizations).](@animation:tut_anm_anim)

Both folds lie inside the computed path. The counts include the cost of polishing and depend on the stopping rules. To compare equal endpoints, use the [separate fixed-section experiment](anm.md). A factorization count measures only part of the work, especially when the residual is expensive to expand.

## Push a polynomial towards a pole

The first component of the next vector has five successive coefficients equal to one. If this pattern continues, its exact sum is ``a/(1-a)``. At ``a=0.9`` the missing tail alone is ``a^6/(1-a)``, greater than five. The remaining components start at successively higher powers and share the same pole.

[tut_anm-3](@example)

The common denominator recovers the geometric sum at this point. The zero of the denominator at one still blocks the forward step. For a general branch, inspect [`pade_roots`](@ref), compare independently fitted successive orders and test the original equations. See [Najah1998](@cite), pp. 47–48, and [Elhage-Hussein2000](@cite), pp. 6989 and 6992.

## Recover the fold from a normalized response

Return to the parabola, starting at ``u_0=0.1`` and moving towards the origin. The state derivative is ``2u``. With a unit probe the normalization keeps the response fixed at ``1/(2u_0)``, so the indicator must be ``\mu(a)=u(a)/u_0``. Its first coefficient has the sign of the incoming state tangent.

[tut_anm-4](@example)

[Left: degree-5 Taylor truncation breaking down near the real pole a = 1 while the common-denominator vector Padé approximant reproduces a / (1 − a) exactly. Right: corrected Vannucci fold indicator crossing zero at the parabola fold, contrasted with the zero-slope error of the uncorrected formula.](@drawing:tut_anm_pade_pole)

The first-order equation printed in [Vannucci1998](@cite), p. 1372, Eq. (31), omits the change of tangent stiffness acting on the initial response. Omitting it here would give zero slope. The assertion checks the corrected coefficient before testing the location of the zero. See [anm](@manual) for coefficient matching and [singularities](singularities.md) for classifying the event.

## Test a non-polynomial residual

Use the exponential in the Bratu equation directly. The residual must accept Taylor coefficients throughout the calculation. Converting an intermediate value to `Float64` can discard its dependence on the arc coordinate.

[tut_anm-5](@example)

[Left: fourteen continuous order-16 asymptotic numerical arcs traversing the non-polynomial exponential Bratu fold without manual quadratic recasting. Right: decay of native Cauchy-product Taylor coefficient norms across three arcs.](@drawing:tut_anm_bratu_jet)

Compare this load with the 32-interval result in [the fold tutorial](tutorial-folds.md). The analytic continuum load from [Boyd2003a](@cite) is a separate grid check. For a new problem, vary the order with the grid and coordinate scales fixed, compare the same endpoint and monitor the residual inside each arc. If an event offers two directions, move on to [branch switching](tutorial-branching.md).
