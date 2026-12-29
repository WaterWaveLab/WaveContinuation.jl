<!-- Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org) -->
# Symmetries and wave observables

Fix the position of a travelling wave before solving for its speed, then check which physical quantities turn as the wave grows.

A translated copy of a profile solves the same equations. This freedom leaves a null direction even on a regular family. A phase condition selects one representative. A separate choice of mean level determines which speed you report. The [wave tutorial](tutorial-waves.md) illustrates both choices. See [symmetries](@manual) for the augmented equations and [models](@manual) for the wave normalizations.

## Fix the phase and solve for the drift

For a group action ``g(\theta)`` let ``T(v)`` be the derivative of ``g(\theta)v`` at zero. Translation by ``v(x-\theta)`` gives ``T(v)=-v_x``. The freezing method of [Beyn2004](@cite) and [Beyn2014a](@cite), pp. 105–107, solves ``\Phi(v,p)-cT(v)=0`` together with ``\langle v-v_0,T(v_0)\rangle_Q=0``. The additional unknown ``c`` is the drift speed. Reversing the group action reverses its sign. Import continuous symmetry tags directly from `WaterWaveBase`: `Translation1D()`, `Translation2D()`, `PhaseRotation()`, and `GalileanBoost()`.

```@docs
SymmetryFreezer
freeze_symmetry
```

## Check that the template still fixes position

With several generators inspect ``G_{ij}=\langle T_i(v_0),T_j(v)\rangle_Q``. An invertible matrix means that moving along the orbit changes the phase conditions independently. A nearly singular matrix calls for a closer template or a check for a vanishing generator. At a flat profile translation leaves the state unchanged, so changing the template alone cannot recover its position. See [Rowley2003](@cite), pp. 1260–1262, and [Beyn2014a](@cite), pp. 114–115.

Pass the complete state, including drift speeds, to `symmetry_slice_matrix(prob, u, p)`. To move the template, use `prob = update_symmetry_reference(prob, u; p = p)`. This checks that the generators at the new template are independent. Supply the parameter whenever the problem factory provides the generators.

```@docs
symmetry_slice_matrix
update_symmetry_reference
```

## Check conservation with an extra unknown

For a first integral ``H`` add ``\alpha\nabla H`` to the vector field as in [Munoz-Almaraz2003](@cite) and Chapter 9 of [Krauskopf2007](@cite), pp. 272–274. Balance the new unknown with a constraint, for example a fixed monitor. If the original field is orthogonal to the gradient, taking the inner product with that gradient gives ``\alpha\lVert\nabla H\rVert^2=0``. On a regular level the artificial coefficient must vanish. A small residual with a nonzero coefficient deserves investigation.

```@docs
HamiltonianUnfolding
unfold_hamiltonian
```

## Compare extrema using arclength

Track speed ``c``, energy ``E`` and impulse ``I`` separately. A zero of ``dc/ds`` makes differentiation with respect to speed unreliable. A small ``dI/ds`` makes the ratio ``dE/dI`` unreliable. For periodic waves compare ``dE/ds-c\,dI/ds`` directly near such points. See [Saffman1985](@cite), pp. 169–174, and [Tanaka1986](@cite), pp. 650–655.

With the monitors `:energy` and `:momentum`, call `r = energy_momentum_ratio(br)`. The fields `r.dEdI`, `r.dEds` and `r.dIds` give the ratio and the two arclength derivatives, respectively. When the branch parameter is the wave speed, check how close `r.dEds .- parameters(br) .* r.dIds` stays to zero. This test avoids dividing by a small impulse derivative.

The functions below estimate derivatives from neighbouring samples. The Euler checks in the figure differentiate the integral formulas along the stored tangents. These two procedures have different errors.

```@docs
branch_derivative
turning_points
energy_momentum_ratio
```

## Locate three turns on the Whitham branch

The dimensionless waves below use the dispersion law of [Whitham1967a](@cite), pp. 22–23. For period ``2\pi`` solve with integration constant ``B=0`` as in [Kalisch2017](@cite), Section 3.1. Removing the mean ``w_0`` preserves crest to trough height ``H`` and changes speed to ``\tilde{c}=c-3w_0/2``, following [Carter2023](@cite), pp. 904–905.

[The Whitham speed minimum, the maximum squared norm and the zero-mean speed maximum occur at different heights. The profiles show the sharpening crest. The two rows below compare energy derivatives with the speeds of periodic and solitary Euler waves.](@drawing:whitham_stokes_waves)

All three turns are results for the **128-mode discrete branch** in a cosine basis. The first minimum of ``c`` is [whithamCMin](@number) at height [whithamHMin](@number). The squared norm ``V_2=\int_{-\pi}^{\pi}\varphi^2\,dx/\pi`` reaches a maximum at [whithamHV2Max](@number). The zero-mean speed then reaches [whithamCTildeMax](@number) at height [whithamHCTildeMax](@number).

These turns come from differentiating the profile equation with height prescribed. At the third turn, evaluating the same 128-mode profile on 256 midpoint nodes gives residual [whithamRefinedResidual](@number). This check measures how well the profile satisfies the equation on a finer grid. Establishing the accuracy of the turning heights requires recomputing them with more modes. Use the [Whitham branch](@data:whitham_branch) and [profiles at three heights](@data:whitham_profiles) to compare shape and resolution.

## Test the periodic Euler wave away from the grid

The deep-water conformal equation follows [Babenko1987a](@cite) and [Deconinck2024](@cite). At steepness ``H/L=0.10``, truncation at harmonic 48 gives speed [stokesSpeedAt010](@number). The maximum of ``\lvert dE/dI-c\rvert`` along the sampled branch is [stokesMaxRatioErr](@number).

Check Bernoulli independently at 1025 positions including crest and trough. Over the same steepnesses through ``0.105``, the largest spread falls from [stokesBernoulliSpreadM48](@number) to [stokesBernoulliSpread](@number) on increasing the last harmonic to [stokesBernoulliModes](@number). The [Stokes data](@data:stokes_branch) pair the two resolutions at each steepness.

## Resolve the solitary crest

For a solitary Euler wave the circulation ``\Gamma`` enters the momentum. The identity in [Longuet-Higgins1974a](@cite), pp. 5–6, gives ``dE/d(I-\Gamma)=F`` in depth and gravity units. With 96 modes the maximum discrepancy on the [solitary branch](@data:solitary_euler) is [solitaryRatioErr](@number). This test alone tells little about the crest.

At the Froude number ``F=1.274236297977903`` of [Clamond2013](@cite), p. 37, Table 1, the computed crest rises from [solitaryCrestN96](@number) to [solitaryCrestCD2013](@number) on increasing the mode count from 96 to [solitaryCrestModes](@number). The [refinement data](@data:solitary_refinement) keep the conformal half length at 16. Vary that length separately to estimate the effect of truncating the infinite domain.

[waves_table](@table)
