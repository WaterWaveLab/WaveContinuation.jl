<!-- Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org) -->
# Folds and branch points

Decide whether a turn in the parameter belongs to one smooth solution curve or marks a meeting of two families.

For ``n`` equations ``\Phi(u,p)=0`` in ``z=(u,p)`` write ``A=\Phi_u``, ``b=\Phi_p`` and ``J=[A\quad b]``. A singular state derivative ``A`` alone does not distinguish the two cases. The extra column ``b`` is decisive. See [singularities](@manual) for the defining systems.

## Test for a quadratic fold

Suppose ``A`` has rank ``n-1`` with right null vector ``v`` and left null vector ``w``. If ``w^T b\neq 0``, the full derivative has rank ``n`` and the tangent is proportional to ``(v,0)``. Choose a local coordinate with initial state derivative ``v``. Differentiating twice along the curve gives ``p''=-w^T\Phi_{uu}[v,v]/(w^T b)``. A nonzero numerator confirms a quadratic fold.

The method `:moore_spence` solves for a normalized null vector together with the point, following [Moore1980](@cite). The default `:minimal_bordered` adds just one scalar test to the residual as in [Govaerts2000](@cite), pp. 71–75. Check both `sp.converged` and `sp.diagnostics.is_quadratic_fold`. The [fold tutorial](tutorial-folds.md) checks the curvature by hand.

```@docs
locate_fold
```

## Refine a candidate branch point

At a simple crossing ``J`` has rank ``n-1`` and a two-dimensional kernel. The system in [Govaerts2000](@cite), p. 249, equation (7.132), solves ``\Phi+\gamma w=0``, ``J^T w=0`` and ``w^T w=1``. The artificial scalar ``\gamma`` vanishes at a branch point. Supply `incoming_tangent` from the known family so the two tangent lines can be identified.

```@docs
locate_branch_point
```

## Recover the two tangent lines

Let ``v_1,v_2`` span the kernel of ``J`` and set ``q_{ij}=w^T\Phi_{zz}[v_i,v_j]``. For a possible tangent ``xv_1+yv_2`` the projected quadratic equation of [Allgower2003](@cite), pp. 88–90, is ``q_{11}x^2+2q_{12}xy+q_{22}y^2=0``. Two distinct real lines require ``q_{12}^2-q_{11}q_{22}>0``. Dividing through by ``x^2`` can lose a line with ``x=0``.

Check `bp.converged` and `bp.diagnostics.is_simple_bp` before using the returned `incoming` and `secondary` directions. The [pitchfork and detached loop](deflation.md#Connected-and-detached-families) illustrate the distinction. The two arms of the pitchfork share one tangent line at the origin.

```@docs
branch_directions
```

## Leave the incoming branch

The algebraic strategy predicts along the secondary tangent and corrects in a plane that excludes the intersection. The transverse strategy steps in the kernel direction orthogonal to the incoming tangent. The desingularized strategy first solves for a jump away from the known curve. See [Keller1986](@cite), pp. 85 and 94–96, and [Dankowicz2013](@cite), pp. 458–461.

Request `direction = :both` to follow both orientations. In the [branching tutorial](tutorial-branching.md), check opposite state signs and the original equations on the returned arms. Switching requires a point shared by the two branches. For a separate family start with [deflation](deflation.md).

```@docs
switch_branch
```
