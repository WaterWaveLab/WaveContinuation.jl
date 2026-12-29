<!-- Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org) -->
# Tutorial on wave speed, phase and energy

Decide which quantity turns first on a travelling-wave branch and whether the spatial resolution supports that conclusion.

Start Julia as in [the first example](index.md). Run the five parts of `docs/examples/tut_waves.jl` in one session with `WaveContinuation`, `WaterWaveBase` and `LinearAlgebra`. See [tutorial-waves](@manual) for the equations. The examples use dimensionless variables and even wave profiles of period ``2\pi``.

## Predict the drift of a rotating state

Write the state as ``v=(x,y)`` with generator ``T(v)=(-y,x)``. The field has a radial part ``(x^2+y^2-p)v`` and a rotation ``T(v)/2``. Freezing subtracts ``cT(v)``. The template ``(1,0)`` sets ``y=0``, so on the positive branch predict ``x=\sqrt{p}`` and ``c=1/2``.

[tut_waves-1](@example)

The final component of the augmented state is the speed. The fixed phase selects a nearby representative of each orbit, following [Beyn2004](@cite) and [Beyn2014a](@cite), pp. 105–107. As the radius tends to zero, the generator vanishes and this phase condition loses its ability to distinguish rotations.

## Test the artificial parameter

For the second field, the velocity is perpendicular to the gradient of ``H=(x^2+y^2)/2``. The fixed monitor sets the second coordinate to zero. Add a scalar multiple ``\alpha\nabla H`` to the field as in the conservative unfolding of [Munoz-Almaraz2003](@cite). Taking the scalar product with the state gives ``\alpha(x^2+y^2)=0``. Predict the unfolding parameter on every nonzero solution.

[tut_waves-2](@example)

The new unknown supplies a missing direction in the equations. A persistent nonzero value would signal a failure of the conservation check. See [symmetries and observables](symmetries.md) for the roles of the phase and the gradient.

## See why two speed conventions give different turns

For the Whitham equation set gravity and depth to one. The integrated profile satisfies ``L\varphi+3\varphi^2/4-c\varphi=B`` with linear phase speed ``\sqrt{\tanh(k)/k}`` and unit speed at zero wavenumber. Use ``B=0`` as in [Kalisch2017](@cite), §3.1. Subtracting the mean ``w_0`` preserves height and changes speed to ``\tilde{c}=c-3w_0/2``. Requiring the mean and ``B`` to vanish together would leave only the flat solution.

[tut_waves-3](@example)

[Left: Whitham periodic wave speed under the zero-Bernoulli convention versus the zero-mean frame showing distinct turning heights. Right: squared norm V₂ confirming the strict ordering of the three turning points from speed minimum to norm maximum to zero-mean speed maximum.](@drawing:tut_waves_whitham)

The minimum of ``c`` comes first. The maximum of ``V_2=\int_{-\pi}^{\pi}\varphi^2\,dx/\pi`` follows, then the maximum of ``\tilde{c}``. The code prints the height at the first sample of each monitor bracket. The [refined comparison](symmetries.md) solves for the turns on a finer grid. The terminal event at height ``0.72`` stops the search without locating that level exactly.

## Check the energy law for a Stokes train

Now measure length in inverse fundamental wavenumbers and speed in units of the corresponding linear phase speed. The deep-water equation of [Babenko1987a](@cite) uses the multiplier ``K`` with symbol ``\lvert k\rvert``. Retain the constant Fourier coefficient. It enforces zero mean elevation in physical space even though the conformal mean is generally negative.

[tut_waves-4](@example)

[Animated propagation of the deep-water Babenko–Stokes wave family along its continuation branch from gentle swell up to steepness H/L = 0.095, showing crest sharpening, trough flattening, and the climbing phase-speed curve.](@animation:tut_waves_anim)

The boundary event places the last wave at steepness ``H/L=0.095``. The code differentiates sampled energy and impulse and compares ``dE/dI`` with the speed over interior samples. Near a turn of impulse, compare ``dE/ds-c\,dI/ds`` instead. The [periodic wave equations](models.md) give the integral definitions and the frame.

## Look for an unresolved crest

A small residual in the retained modes can coexist with a poorly resolved surface. Along an exact wave the Bernoulli expression ``c^2/(x_{\alpha}^2+y_{\alpha}^2)+2y`` is constant. Here ``\alpha`` is conformal position, ``y`` is elevation and ``x_{\alpha}=1+Ky``. Predict what happens to the spread of this expression and to the last Fourier coefficient as resolution improves.

[tut_waves-5](@example)

[Left: physical Bernoulli head variation across collocation nodes on the final steep Babenko–Stokes wave (spread 1.13 × 10⁻⁸). Right: exponential decay of all 56 retained Fourier cosine amplitudes down to 5.71 × 10⁻¹¹.](@drawing:tut_waves_bernoulli)

The two checks apply to this endpoint and this grid. For a steeper wave, repeat at fixed steepness with more modes and evaluate Bernoulli on an independent grid including crest and trough. Keep wavelength, gravity, reference current and mean level fixed. For solitary waves also vary the length of the computational interval and account for circulation as in [Longuet-Higgins1974a](@cite), pp. 5–6.
