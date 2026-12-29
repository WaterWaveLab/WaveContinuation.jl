<!-- Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org) -->
# Tutorial on finding a second family

Choose between switching at a crossing and searching at fixed parameter for a family that never touches the one you are following.

Start Julia as in [the first example](index.md). Run the five parts of `docs/examples/tut_branching.jl` in order in one session with `WaveContinuation`. The coordinates are dimensionless. See [tutorial-branching](@manual) for the geometry.

## Predict both directions at a crossing

Factor the equation ``u(u-p)=0``. The primary line ``u=0`` meets the line ``u=p`` at the origin. In coordinates ``(u,p)`` their tangent directions are ``(0,1)`` and ``(1,1)``. To see both from local information, insert ``(u,p)=s(a,b)`` and equate the coefficient of ``s^2`` to zero. This gives ``a(a-b)=0``.

[tut_branching-1](@example)

The full first derivative vanishes at the crossing. The projected second derivative gives two real tangent lines, witnessed by a positive discriminant. Check both `converged` and `diagnostics.is_simple_bp`. See [Govaerts2000](@cite), pp. 248–249, and [Allgower2003](@cite), pp. 78–79.

## Leave the primary line on both sides

The direction perpendicular to the incoming line is ``(1,0)``. A point ``(h,0)`` in that direction has residual ``h^2`` and lies on neither line for nonzero ``h``. Use the second algebraic direction for the prediction and a transverse plane for the correction, following [Keller1986](@cite), pp. 85 and 94–95.

[tut_branching-2](@example)

The code tests ``u=p`` at every point and checks that the two endpoints have opposite signs. Reversing the sign of a null vector can exchange the two returned arms. The geometric checks remain valid.

## Reject an isolated zero

Change the residual to ``u^2+p^2``. At the origin the first derivative still vanishes. The quadratic equation for a direction is now ``a^2+b^2=0``, whose only real solution has zero length. Predict the sign of the discriminant before running the locator.

[tut_branching-3](@example)

[Left: transcritical crossing showing the primary line, both algebraically switched arms of u = p, and why a purely perpendicular predictor misses the branch. Right: level contours of u² + p² showing the isolated zero with negative projected-Hessian discriminant where branch switching is refused.](@drawing:tut_branching_transcritical)

The defining equations converge at the origin, but there is no real outgoing branch. The negative discriminant explains why [`switch_branch`](@ref) refuses the request. A zero discriminant would leave the decision open at this order.

## Search away from the primary family

The next residual is a product. Its first factor gives the line ``u=0.1p``. Its second gives a circle of radius one half centred at ``(u,p)=(2,1)``. At ``p=1`` the three states must be ``0.1``, ``1.5`` and ``2.5``. The factorization proves that the two families are disconnected. The circle lies in ``0.5\leqslant p\leqslant 1.5`` with ``u\geqslant 1.5``. Over the same parameter interval the line has ``u\leqslant 0.15``.

[tut_branching-4](@example)

[Left: original and deflated residuals at p = 1 illustrating how the shifted rank-one deflation pole repels Newton from u₁ = 0.1 toward the detached isola roots at 1.5 and 2.5. Right: number of coexisting roots found by plain continuation versus deflated continuation across p.](@drawing:tut_branching_deflation)

Following the line never presents a switching opportunity. Deflated continuation first advances known solutions to a new parameter and then retries the seeds while excluding each solution already found there. This is the two-pass search of [Farrell2016](@cite), Algorithm 2.1, with the operator of [Farrell2015](@cite). The two factors give an independent count of the expected roots.

## Follow the detached loop through its two turns

Use `[maximum(br_roots_p1)]` to start pseudo-arclength continuation at the upper root ``u=2.5`` when ``p=1``. The brackets make a one-component state vector. The radius predicts the extreme parameters ``1-1/2`` and ``1+1/2``.

[tut_branching-5](@example)

[Animated global bifurcation discovery: deflated continuation sweeps parameter p to locate the detached circular isola away from the primary line u = 0.1 p, and pseudo-arclength continuation then closes the full loop between folds at p = 0.5 and 1.5.](@animation:tut_branching_anim)

Finding a root supplies a starting point. To check closure, compare the state and orientation on returning to a transverse section after a full circuit. The [pitchfork and detached loop](deflation.md) illustrate the two searches. For measured or computed waves, put the states in the same frame and fix free translations before judging their distance. Continue with [the wave tutorial](tutorial-waves.md).
