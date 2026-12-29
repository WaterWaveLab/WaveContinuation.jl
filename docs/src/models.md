<!-- Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org) -->
# Models

Choose how to follow a family of steady waves, how to recognise a turn or a crossing, and which equation to use for the wave profile.

Suppose two waves travel at the same speed. On a single branch the speed may have passed through a maximum. Two branches may also cross, or the waves may belong to separate families. Start with the parabola in the first entry and compare it with the crossing in the third. The two examples have the same singular state derivative at the origin, yet only one offers a choice of branch.

The first five entries use scaled variables. Their conservation checks distinguish a constraint imposed by the method from a physical quantity measured along the branch. The last three give wave equations to supply as residuals. You choose the grid, the units and the observables.

[palc-bordered](@model)

[anm-pade](@model)

[folds-branching](@model)

[deflation](@model)

[symmetry-unfolding](@model)

## Which wave is being continued?

For a periodic train, fix the wavelength and specify the frame in which you measure speed. For a solitary pulse, prescribe the level at infinity and allow the pulse to carry excess water. Subtracting the mean at every step changes the solitary problem.

[babenko-stokes](@model)

[whitham-nonlocal](@model)

[solitary-euler-dispersive](@model)

## How can one check a turn?

Record speed, energy and impulse at the same points. A speed maximum makes differentiation with respect to speed unreliable. Compare derivatives with respect to arclength instead. For a periodic deep-water wave check `dE/ds − c dI/ds`. For a solitary Euler wave in the units above check `dE/ds − c d(I − Γ)/ds`, including the circulation term of [Longuet-Higgins1974a](@cite).

Refine the continuation step and then the spatial grid. For a pulse, also enlarge the interval at fixed mesh spacing. A turn that moves appreciably under any of these checks still needs resolution.
