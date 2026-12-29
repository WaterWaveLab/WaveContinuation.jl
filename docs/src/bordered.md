<!-- Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org) -->
# Bordered linear systems

At a fold the state equations lose one direction, but the extra equation that fixes the step can still determine a unique solution.

Write the two equations as ``Ax+By=f`` and ``C^T x+D_0y=g``. In a continuation step, ``x`` corrects the state and ``y`` corrects the free parameters. See [bordered](@manual) for the elimination formulas and the [fold tutorial](tutorial-folds.md) for a small system you can solve by hand.

## Choose the shape of the answer

For one border, pass vectors `B` and `C` and numbers `D0` and `g` to obtain a scalar `r.y`. For ``m`` borders, give both tall blocks ``n`` rows and ``m`` columns, a square `D0` of order ``m`` and a vector `g`. This convention keeps `r.y` a vector even for one column. Check `r.converged` before using `r.x` or `r.y`.

```@docs
AbstractBorderedSolver
bordered_solve
BorderedSolveResult
```

## See where elimination loses the state

Consider ``\epsilon y+\lambda=1-\epsilon`` with ``y=-1``. The state ``y`` here is `r.x[1]` and the multiplier ``\lambda`` is `r.y`. The full determinant stays at ``-1`` even as the first pivot tends to zero.

At ``\epsilon=10^{-8}`` the first right hand side rounds to one in `Float32`. The exact multiplier for the stored equations is now ``1+\epsilon``, which also rounds to one. Doolittle elimination subtracts those two ones and divides by ``\epsilon``. Crout elimination subtracts two large quantities that round to the same value. Both give a zero state in spite of the last equation. The mixed method uses the defect in that equation to recover the missing unit.

[The left panel measures backward error in both equations and the right panel measures the error in the state. Shaded strips mark exact zeros. At the smallest pivot the two plain elimination methods lose the entire state.](@drawing:bordered_stability)

The table gives the normwise backward errors. At the smallest pivot the Doolittle error is [bedF32Error](@number) and the mixed error is [bemF32Error](@number). The respective absolute state errors are [bedF32StateError](@number) and [bemF32StateError](@number). Download the [errors for each pivot and solver](@data:bordered_comparison).

[bordered_table](@table)

## Select a factorization

Use a direct solve of the full matrix as a reference. The analyses in [Govaerts1991](@cite) and [Govaerts1993](@cite) explain why the order of elimination matters. Section 3.6.2 of [Govaerts2000](@cite), p. 63, calls Doolittle block elimination **BED** and Crout block elimination **BEC**. The mixed algorithm **BEM** on p. 65 combines a Doolittle estimate with a Crout correction for one border. The recursive algorithm **BEMW** in Section 3.6.3, pp. 65–66, applies this procedure to wider borders.

Use `BEMBordered()` for either width. Its default fallback uses the full matrix if a core solve, a denominator or the accuracy check fails. Inspect `r.used_fallback` to see whether the solver changed methods.

```@docs
DirectBordered
BEDBordered
BECBordered
BEMBordered
```

## Reuse the blocks at one point

Compute `F = factorize_bordered(A, B, C, D0)` once. Each call to `bordered_solve(F, f, g)` changes only the right hand side. Use `transpose = true` for the transposed system. This reuse pays off when computing [successive Taylor coefficients](anm.md). Rebuild the factorization whenever a block changes, including the tangent row.

```@docs
BorderedFactorization
factorize_bordered
```

## Resolve one missing direction

Suppose the core has rank ``n-1`` with left and right null vectors ``\psi`` and ``\phi``. With one border, ``\psi^T B\neq 0`` determines the multiplier and ``C^T\phi\neq 0`` determines the remaining state component. See [Keller1986](@cite), p. 67, Lemma 4.9, and [Cliffe2000](@cite), p. 51, Lemma 3.1, for these rank conditions. If the full matrix is singular, even a small residual cannot establish uniqueness.

```@docs
singular_core_solve
```

## Work with matrix actions

Supply `op(v, y)` returning both blocks of the product. For a transpose solve supply `transpose_op` as well. Restarted GMRES from [Saad1986](@cite), pp. 859–862, acts on the full system with right preconditioning. For a core split into two fields, the construction in [ADijkstra2014](@cite), pp. 16–17, equations (3.24)–(3.26), eliminates the first field while retaining the border in the reduced solve.

```@docs
KrylovBordered
TwoLevelBorderedPreconditioner
```

## Check both original equations

Write the full system as ``Mz=b``. The normwise backward error in [Higham2002](@cite), p. 120, Theorem 7.1, is ``\lVert b-Mz\rVert_{\infty}/(\lVert M\rVert_{\infty}\lVert z\rVert_{\infty}+\lVert b\rVert_{\infty})``. The separate values `residual_x` and `residual_y` reveal which equation remains unsatisfied. For an operator, `op_norm_est` estimates the matrix norm in this diagnostic. The Krylov stopping test checks the original residual directly.

```@docs
rigal_gaches_error
```
