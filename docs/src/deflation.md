<!-- Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org) -->
# Deflation and detached branches

Search for another solution at a fixed parameter after Newton iteration has already found one root.

A continuation step follows a known curve. It can miss a second curve that never meets the first. Deflation changes the residual near solutions you already have, so you can try the same initial guess again. See [deflation](@manual) for the derivation and the [branching tutorial](tutorial-branching.md) for the search.

## Connected and detached families

On the left, ``u(u^2-p)=0`` and ``v=u^2`` give a pitchfork. Both nonzero arms meet the trivial family at the origin. Use [branch switching](singularities.md) there. On the right the scalar equation is ``(u-0.1p)((u-2)^2+(p-1)^2-1/4)=0``. It describes a line and a circle of radius one half. The line never intersects the circle.

[The two arms on the left start at one computed branch point. On the right the roots found by deflation provide a starting point on the detached circle. Continuation then follows the circle through both turns.](@drawing:branching_isola)

At ``p=1`` predict ``u=0.1`` on the line and ``u=1.5`` and ``u=2.5`` on the circle. Starting with just the origin, the search finds [isolaDiscoveredMax](@number) solutions at this section. Following the largest one gives limiting parameter values [isolaLeftParam](@number) and [isolaPeakParam](@number). Compare the [pitchfork arms](@data:pitchfork) with the [roots and continuation traces on the line and circle](@data:deflation_isola). In the second file, series 0 and 1 trace the two curves, series 2 contains the discovered roots and series 3 marks the folds.

## Suppress known roots at the current parameter

For a known state ``u_i`` use the factor ``m_i=\lVert u-u_i\rVert_Q^{-r}+\sigma`` in a state metric ``Q``. The default power is two and the shift is one. Choose ``r\geqslant 1`` to suppress simple roots and ``\sigma\geqslant 0``. A positive shift keeps each factor away from zero at large distances. See [Farrell2015](@cite), Section 2, and [Trefethen2017a](@cite), p. 202 and Exercise 16.4 on p. 208.

Multiply the factors to form ``m=m_1\cdots m_N``. The modified residual ``G=m\Phi`` retains the other zeros. A known root is now a pole of the multiplier. Avoid starting exactly there.

```@docs
DeflationOperator
deflation_factor
deflated_residual
```

## Reuse the ordinary Newton solve

Let ``J=\Phi_u`` and ``w=\nabla\log m``. After removing the common factor ``m``, the modified Jacobian is ``J+\Phi w^T``. Solve ``Js=-\Phi`` once. The Sherman–Morrison identity in [Keller1986](@cite), p. 35, Lemma 2.29, gives the deflated step ``s/(1-w^T s)``, as in [Farrell2015](@cite), equations (3.1)–(3.4).

A small denominator can amplify an otherwise accurate step. Inspect `status` and `converged`. Verify `raw_residual` in the original equations and `min_distance` from all known roots before keeping the answer.

```@docs
deflated_newton
```

## Search a sequence of parameter values

The two passes of [Farrell2016](@cite), Algorithm 2.1, use states from the previous parameter as seeds. The first pass tries to carry each seed forward and deflates each solution as soon as it is found. The second repeats the search from the same seeds for further solutions at this parameter.

Check `counts`, `total_discovered` (the cumulative number of additional roots uncovered during Pass-2 discovery searches beyond Pass-1 continuations), and `solutions`. A coarse grid can step over a whole loop, and the seeds or `max_discoveries` can limit the search even on a fine grid. A list of distinct roots alone cannot establish completeness. Once you find a new root, [follow its branch](palc.md) to learn which roots belong together.

```@docs
deflated_continuation
```
