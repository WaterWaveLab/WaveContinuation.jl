<!-- Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org) -->
# WaveContinuation.jl

Follow a family of steady waves through a maximum of speed, find where a second family branches off, or search for waves on a separate loop.

You supply a vector of equations ``\Phi(u,p)=0`` and one solution. The state ``u`` might contain the Fourier coefficients of a wave, and the parameter ``p`` might be its speed. At a fold the speed reverses direction while the profile keeps changing. WaveContinuation follows the state and the parameter together.

## Install

Use Julia 1.10 or later. Start Julia in any folder and run these lines once.

```text
using Pkg
Pkg.Registry.add("General")
Pkg.Registry.add(Pkg.RegistrySpec(
    url="https://github.com/WaterWaveLab/WaterWaveRegistry.git"))
Pkg.activate("continuation"; shared = true)
Pkg.add("WaveContinuation")
```

Start the examples with `julia --project=@continuation`. The solver uses `WaterWaveBase` and the Julia standard library `LinearAlgebra`.

## Find two folds in one run

Take ``p=u^3-u``. The slope ``3u^2-1`` vanishes twice, so the two loads must be ``\pm 2/(3\sqrt{3})``. Start at ``u=1.3`` and move towards smaller loads. The asymptotic numerical method of [Cochelin1994](@cite) builds a succession of short arcs.

[first](@example)

The function [`folds`](@ref) returns the located turns. Each has a `point` holding the state and parameter, a `converged` flag and a separate test `diagnostics.is_quadratic_fold`. Sorting the two loads makes the comparison easy. Keep the original order when reconstructing the path.

## Recognise a turn on a grid

The Bratu problem has two temperature profiles at the same positive load below its critical value. The exact family in [Boyd2003a](@cite), p. 194, gives the limiting load [bratuExactLoad](@number) on the unit interval. On 64 intervals the two continuation methods agree on [bratuN64Load](@number). The remaining discrepancy comes mainly from the spatial grid.

[The Bratu load turns while the centre value continues to increase. The two methods follow the same curve on the left. Doubling the number of intervals cuts the load error by about four on the right.](@drawing:bratu_fold)

Download the [computed branch](@data:bratu_branch) and the [grid refinement results](@data:bratu_convergence). See [overview](@manual) for the continuation problem and [tutorials](@manual) for the worked examples.

## Choose a tutorial

Start by [crossing a fold](tutorial-folds.md) and separating linear solve error from grid error. Then [test a Taylor arc](tutorial-anm.md) and decide whether a rational extension is safe. If a second solution is the goal, [distinguish a crossing from a detached loop](tutorial-branching.md). Finally, [compare wave speeds and energies](tutorial-waves.md) under two choices of mean level.

## Choose a method

Use [pseudo-arclength continuation](palc.md) for a residual with a Jacobian or a Jacobian action. See [bordered systems](bordered.md) when the state derivative becomes singular. Use [Taylor and Padé arcs](anm.md) when the residual accepts power series and matrix factorizations are expensive.

For two families meeting at a point, see [folds and branching](singularities.md). For separated solutions at a given parameter, try [deflation](deflation.md). To fix the position of a wave or check an energy identity, see [symmetries and observables](symmetries.md).

## Equations and checks

The [model catalogue](models.md) gives the assumptions, units and exact checks for each formulation. The wave entries describe residuals to supply on your own grid. See [models](@manual) for their derivations.

[models](@models)

## Notation for the examples

The examples use dimensionless coordinates. Each wave problem specifies the reference frame and the length and speed scales.

[continuation](@notation)

## Julia help

```@docs
WaveContinuation.WaveContinuation
```
