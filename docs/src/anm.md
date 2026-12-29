<!-- Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org) -->
# Taylor and Padé arcs

Use the asymptotic numerical method when you can evaluate the residual on power series and want many points from one factorization.

Each arc starts at a solution ``z_0=(u_0,p_0)`` with unit tangent ``t``. The coordinate ``a=t^T W(z-z_0)`` measures displacement along this initial tangent in the metric ``W``. It agrees with arclength to first order. See [anm](@manual) for the recurrence and the [arc tutorial](tutorial-anm.md) for a test of its range.

## Supply ordinary Taylor coefficients

Write ``z(a)=z_0+az_1+\cdots+a^P z_P`` with ``z_k=z^{(k)}(0)/k!``. For instance, the second coefficient of ``\exp(a)`` is one half. The call `jet_coeff(j, 2)` returns that coefficient. In a vector of coefficients the constant occupies index one. The series arithmetic follows [Hairer1993a](@cite), pp. 47–49, and [Karkar2012](@cite), pp. 36–38. Keep the element type of the input when allocating work arrays in the residual.

For a quick check take `j = ContinuationJet([1.0, 1.0, 0.5])`. The order is two. At ``a=1`` the polynomial has value ``2.5`` and derivative ``2``. Both differ from the corresponding values of the exponential because the series ends at degree two.

```@docs
ContinuationJet
jet_order
jet_coeff
jet_eval
jet_deriv
evaluate_taylor_jet
```

## Build one arc

The construction of [Cochelin1994](@cite), [Cochelin1994a](@cite) and [Potier-Ferry1997](@cite) starts with ``z_1=t``. At order ``k\geqslant 2`` set the unknown coefficient to zero and evaluate the residual series through that order. Call its last coefficient ``r_k``. Solve ``\Phi_z(z_0)z_k=-r_k`` together with ``t^T Wz_k=0``. Every order uses the same [bordered matrix](bordered.md). Optional Newton corrections at the endpoint can require further factorizations.

```@docs
ANM
compute_anm_arc
ANMArc
```

## Decide whether to extend the polynomial

The simultaneous Padé fit uses one denominator for all components, following [Najah1998](@cite), pp. 47–48, and [Elhage-Hussein2000](@cite), pp. 6984 and 6989. With ``P`` orders its degree is at most ``P-1``. A second fit uses one fewer order. Agreement between the fits helps select a step. Check the zeros of the denominator and the residual in the original equations as well.

For degree greater than two, [`pade_roots`](@ref) computes the eigenvalues of a companion matrix in `Float32` and `Float64`. In extended precision such as `Double64` or `BigFloat` it uses Bairstow's method, described in [Elhage-Hussein2000](@cite), Appendix B, pp. 6998–7000.

The step also requires a conservative check for real roots on `[0, a_end]` for both the current denominator `d` and the lower-order denominator `d_prev`. If the Bernstein coefficients of a polynomial on an interval all have the same strict sign, the polynomial cannot vanish there. An inconclusive sign test leaves open the possibility of a pole. It does not establish that one exists.

```@docs
vector_pade
pade_roots
```

## Distinguish a radius from a forward pole

In the left panel the tangent at the origin gives ``p=a``. Define ``D=(1+2a)(1-a)``. The exact components are ``u_1=a^2/(1+2a)``, ``u_2=a^3/D`` and ``u_3=10^{-5}a^4(1+10^{-3}a^2)/D``. This constructed branch has poles at ``-0.5`` and ``+1``. The nearer pole lies behind the origin and limits the Taylor radius to [padeRadius](@number). Along the positive axis the first pole is at [padePole](@number).

At order five and tolerance ``10^{-7}`` the polynomial stops at [taylorEnd](@number). The rational approximation reaches [padeEnd](@number). The small term of degree six in the third numerator leaves a measurable defect. The [sampled residuals](@data:anm_pade_arc) check that defect at the reported points.

[The left panel compares the original residuals of a polynomial and a rational arc. The right panel follows a cubic through both folds and marks the end of each arc with a square.](@drawing:anm_pade_arc)

Check `arc.use_pade` to see which representation survived the tests. Evaluate the arc from zero through `arc.a_end`. The proposed `arc.a_max` can exceed the accepted length after a failed residual check or a boundary crossing. A polished endpoint is stored on the branch. Evaluating the interpolant there gives the value before polishing.

```@docs
evaluate_arc
evaluate_arc_derivative
```

## Count factorizations on the cubic

The right panel follows ``p=u^3-u`` from ``u=-1.4`` to ``u=1.4`` with ``ds^2=du^2+dp^2/5`` and tolerance ``10^{-8}``. With a step cap of `0.0385`, [pseudo-arclength continuation](palc.md) takes [scurvePalcSteps](@number) steps and [scurvePalcFactors](@number) factorizations. Polynomial continuation at order 20 without polishing takes [scurveAnmArcs](@number) arcs and [scurveAnmFactors](@number) factorizations. The [cubic data](@data:scurve_comparison) distinguish arc endpoints from interpolated samples. Changing the step cap changes this comparison.

## Interpret a zero of the indicator

The normalized response in [Vannucci1998](@cite), p. 1372, satisfies ``A(a)V(a)=\mu(a)f`` with ``A=\Phi_u``. Matching powers gives ``A_0V_k=\mu_k f-\sum_{j=1}^k A_jV_{k-j}``. In particular, the first right hand side contains ``-A_1V_0``. For a symmetric quadratic term ``Q(U,U)`` the derivative contributes ``2Q(U_j,v)`` at order ``j``. Both contributions matter when using equations (26)–(31).

Choose a probe and a normalization that couple to the near-null direction. A zero of the series for ``\mu`` suggests a singular state Jacobian. Test the full derivative to [distinguish a fold from a branch point](singularities.md).

```@docs
anm_bifurcation_indicator
```
