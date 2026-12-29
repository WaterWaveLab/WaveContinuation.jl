// Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)
#import "/WaterWaveDocs/manual.typ": *
#pagebreak(weak: true)
= Four worked tutorials <tutorials>

Each tutorial below centres on one concrete mathematical and numerical decision in nonlinear continuation. Start Julia in the `WaveContinuation` environment as in @quickstart and run the five parts of any tutorial in order within a single session. Only `WaveContinuation`, `WaterWaveBase` (for symmetry tags in @tutorial-waves), and Julia's standard `LinearAlgebra` library are required.

== Crossing folds without losing digits <tutorial-folds>

*Predict the fold by hand.* Consider the canonical fold $u^2 - p = 0$ with $u in bb(R)$ and $p in bb(R)$. By hand, the unique fold lies at $(u^*, p^*) = (0, 0)$, the branch parameter satisfies $p(u) = u^2$ with curvature $p'' (0) = 2$, and every point $p > 0$ has two symmetric branches $u = plus.minus sqrt(p)$. Starting on the upper arm $(u_0, p_0) = (1, 1)$ and walking in the negative-$u$ direction tests whether pseudo-arclength continuation rounds $p = 0$ smoothly without slowing or reversing.

#example("tut_folds-1")

#drawing("tut_folds_geometry",placement:none,width:98%,caption:[Left: pseudo-arclength tangent step and orthogonal correction plane rounding the quadratic fold of $p = u^2$. Right: adaptive Moore–Penrose continuation tracing both folds of the cubic S-curve.]) <fig-tut_folds_geometry>

With #name("PALC") and the default #name("BEMBordered") solver, the branch rounds the origin cleanly and #name("locate_fold") recovers $p^* = 0$ and curvature $|p''| = 2$ to machine precision, following @Keller1986, pp. 66–68, and @Govaerts2000, Section 4.1.2. See @palc and @singularities for the tangent and minimal-bordered fold equations.

*Trace two folds on a cubic S-curve.* Next take $u^3 - u - p = 0$. Differentiating gives $3 u^2 - 1 = 0$, so exact folds sit at $u^* = plus.minus 1 / sqrt(3)$ and $p^* = minus.plus 2 / (3 sqrt(3)) approx minus.plus 0.3849001795$. Starting from the upper branch at $u = 1.3$ and walking downward forces the solver around both turns in sequence.

#example("tut_folds-2")

#animation("tut_folds_anim",placement:none,width:98%,caption:[Four stages of the Bratu profile $u(x)$ crossing the critical fold at $lambda_c = 3.512$ from the lower arm onto the upper unstable arm, paired with the animated Moore–Penrose S-curve traversal on the online tutorial page.]) <fig-tut_folds_anim>

Adaptive Moore–Penrose continuation with #name("AllgowerGeorgController") locates both folds to ten digits in 32 stored branch points (31 continuation steps) and 126 bordered factorizations, verifying @Allgower2003, Sections 3.2–3.3 and Chapter 6.

*Trigger single-precision failure at a fold.* Near a fold, the state Jacobian $F_u$ becomes nearly singular while the full bordered matrix stays well-conditioned. Use `bordered_solve(A, B, C, D0, f, g; solver)` (implementing the algorithms of @bordered and documented in the API reference). Form the `Float32` embedded two-by-two system with $A = "diag"(1, 2^(-25))$ (pivot $epsilon = u_m / 2$), border $b = c = (0, 1)^T$, corner $d = 1$, right-hand side $f = (0, 1)^T$, and $g = 0$ (whose exact second state component is $x_2 = -1 / (1 - epsilon) approx -1$, rounded to $-1$ in `Float32`), and compare #name("BEDBordered"), #name("BECBordered"), and #name("BEMBordered").

#example("tut_folds-3")

Doolittle block elimination (`BEDBordered`) and Crout block elimination (`BECBordered`) both return $hat(x)_2 = 0$, losing every digit of the state component with Rigal–Gaches backward error $0.3333$. Mixed block elimination (`BEMBordered`), proved in @Govaerts1991, Proposition 3.1 and Theorem 3.5, and illustrated in @thm-f32-bem, returns $hat(x)_2 = -1.0$ with backward error $9.93 times 10^(-9)$. See @bordered and @fig-bordered_stability.

*Recover and cross-check the Bratu PDE fold.* Discretize the one-dimensional Bratu boundary-value problem $u'' + lambda e^u = 0$ on $[0, 1]$ with $u(0) = u(1) = 0$ on $N = 32$ intervals, continue around the fold with #name("PALC"), and refine the fold independently using both `:minimal_bordered` and `:moore_spence` (@Moore1980, p. 569, Eq. (2.1); @Govaerts2000, Section 4.1.2).

#example("tut_folds-4")

#drawing("tut_folds_bratu_bem",placement:none,width:98%,caption:[Left: `Float32` state and backward errors at a near-singular fold pivot showing complete digit loss in Doolittle and Crout block elimination and machine-precision recovery in mixed elimination (`BEMBordered`). Right: Bratu fold branches on $32$ and $64$ intervals converging at second order to Boyd's continuum limit.]) <fig-tut_folds_bratu_bem>

Both refinement systems agree to all twelve printed digits at $lambda_c (32) = 3.512044932444$ and centre value $u(1/2) = 1.186516441396$.

*Verify spatial convergence to the continuum limit.* Repeat the discrete Bratu fold on $N = 64$ intervals and compare the errors against the exact continuum critical load $lambda_c = #number("bratuExactLoad")$ (@Boyd2003a, p. 194, Eqs. (15)–(18), rescaled to $[0, 1]$).

#example("tut_folds-5")

Halving the mesh spacing reduces the load error from $0.001786$ to $0.0004463$, a ratio of $4.001$ matching theoretical second-order convergence ($O(N^(-2))$).

*Checklist for fold continuation.* Keep #name("BEMBordered") as the default bordered solver, verify both `sp.converged` and `sp.diagnostics.is_quadratic_fold` on every refined fold, check grid convergence before quoting physical turning loads, and switch to `Double64` or `BigFloat` whenever delicate cancellation demands more than sixteen digits.

#pagebreak(weak: true)
== High-order asymptotic arcs and vector Padé <tutorial-anm>

*Check a single high-order asymptotic arc.* On the parabola $u^2 - p = 0$ starting from $(u_0, p_0) = (0.5, 0.25)$ along the tangent $(1 / sqrt(2), 1 / sqrt(2))$, setting $s = u - 0.5$ gives $a = sqrt(2) s + s^2 / sqrt(2)$, whose local inverse carries a square-root branch point rather than terminating at degree two. Computing an order-16 arc with #name("compute_anm_arc") uses a single bordered factorization and checks the endpoint residual automatically (@Cochelin1994; @thm-jet-anm).

#example("tut_anm-1")

The single order-16 Taylor arc advances by $a_"end" = 0.242028$ with endpoint residual $8.82 times 10^(-11)$ and `anm_arc0.use_pade == false`.

*Compare factorization cost on the cubic S-curve.* Trace $u^3 - u - p = 0$ across both folds with #name("ANM") (`order = 20`, Newton endpoint polish enabled in the default Euclidean metric) and compare its total matrix factorizations directly against fixed-cap #name("PALC") (`step = 0.05`) over the same parameter span.

#example("tut_anm-2")

#animation("tut_anm_anim",placement:none,width:98%,caption:[Four stages along the cubic S-curve comparing cumulative matrix factorizations of order-$20$ asymptotic numerical arcs against fixed-step pseudo-arclength continuation ($16$ arcs and $32$ factorizations versus $103$ steps and $329$ factorizations; animated on the online tutorial page).]) <fig-tut_anm_anim>

Asymptotic continuation completes the full S-curve in 16 arcs (32 factorizations including endpoint polish), whereas fixed-cap pseudo-arclength continuation takes 103 steps and 329 factorizations, a tenfold factorization reduction. See @anm and @fig-anm_pade_arc (which uses metric $"diag"(1, 0.2)$ without endpoint polish to achieve 9 factorizations).

*Break a Taylor arc near a real pole and recover with vector Padé.* Construct a four-component degree-5 vector series whose first component is the geometric series $sum_(k = 1)^5 a^k$ approximating $a / (1 - a)$ (exact value $9.0$ at $a = 0.9$, real pole at $a = 1$). Truncated at degree 5, the Taylor polynomial gives only $3.6856$ at $a = 0.9$, whereas #name("vector_pade") (@Najah1998, pp. 47–48; @Elhage-Hussein2000, pp. 6997–6998; @thm-vector-pade) and #name("pade_roots") detect the real pole at $a = 1.0$ and reproduce $9.0$ to full precision.

#example("tut_anm-3")

Always verify `fit.valid` and keep every evaluation strictly inside the nearest positive real pole reported by #name("pade_roots") and excluded by the Bernstein guard.

*Locate a fold directly with the corrected Vannucci indicator.* Compute an ANM arc on $u^2 - p = 0$ starting at $(u_0, p_0) = (0.1, 0.01)$ and evaluate #name("anm_bifurcation_indicator") using the corrected recurrence of @thm-vannucci (fixing @Vannucci1998, p. 1372, Eq. (31), as detailed in @corrections).

#example("tut_anm-4")

#drawing("tut_anm_pade_pole",placement:none,width:98%,caption:[Left: degree-$5$ Taylor truncation breaking down near the real pole $a = 1$ while the common-denominator vector Padé approximant reproduces $a / (1 - a)$ exactly. Right: corrected Vannucci fold indicator crossing zero at the parabola fold, contrasted with the zero-slope error of the uncorrected formula.]) <fig-tut_anm_pade_pole>

The corrected indicator starts at $mu_0 = 1.0$ with exact nonzero first-order slope $mu_1 = u_1 / u_0 = -9.805807$ and crosses zero at $a^* = 0.100019$, landing squarely on the fold $(u^*, p^*) = (0, 0)$.

*Handle non-polynomial PDEs natively without quadratic recasting.* Apply #name("ANM") (`order = 16`, `tol = 1e-7`, with endpoint polish) directly to the exponential Bratu residual $u'' + lambda e^u = 0$ on $N = 32$ intervals; #name("ContinuationJet") differentiates `exp(u)` natively through exact Cauchy-product recurrences (@Hairer1993a, pp. 48–49; @thm-jet-anm).

#example("tut_anm-5")

#drawing("tut_anm_bratu_jet",placement:none,width:98%,caption:[Left: fourteen continuous order-$16$ asymptotic numerical arcs traversing the non-polynomial exponential Bratu fold without manual quadratic recasting. Right: decay of native Cauchy-product Taylor coefficient norms across three arcs.]) <fig-tut_anm_bratu_jet>

Native jet differentiation recovers the identical discrete fold $lambda_c (32) = 3.512044932444$ in 14 arcs (28 factorizations at order 16, compared with 14 factorizations at order 20 in @palc) with zero hand recasting.

*Checklist for asymptotic continuation.* Choose #name("ANM") when matrix factorizations dominate runtime on smooth analytic branches, leave `pade = true` enabled to cross complex conjugate or negative poles, inspect `arc.use_pade` and `pade_roots` when an arc shortens near a forward pole, and write residuals with generic scalar math so #name("ContinuationJet") propagates without restricting types to `Float64`.

#pagebreak(weak: true)
== Switching branches and discovering isolas <tutorial-branching>

*Locate a transcritical branch point and compute its null directions.* Consider the scalar equation $u (u - p) = 0$. Two branches intersect transversely at $(u^*, p^*) = (0, 0)$: the trivial branch $u = 0$ with tangent $(0, 1)$ and the oblique branch $u = p$ with tangent $(1, 1) / sqrt(2)$. The projected Hessian @eq-proj-hessian has discriminant $Delta = 1 > 0$.

#example("tut_branching-1")

Online branch-point detection during #name("PALC") invokes #name("locate_branch_point") (@Govaerts2000, p. 249, Eq. (7.132); @thm-branch-cone), converges to $(0, 0)$ with `bp.diagnostics.is_simple_bp == true`, and #name("branch_directions") returns both unit tangents with discriminant $1.0$.

*Switch onto both arms of the secondary branch.* Pass the refined branch point `br_bp` directly to #name("switch_branch") with `strategy = :algebraic` and `direction = :both` to jump onto both signs of the oblique family $u = p$.

#example("tut_branching-2")

Both switched branches stay on $u = p$ to better than $10^(-10)$, reaching opposite endpoints $u = -1.1773$ and $u = 1.1773$.

*Trigger the isolated-zero trap and verify automatic rejection.* Now test the equation $u^2 + p^2 = 0$, whose residual and Jacobian both vanish at $(0, 0)$ even though no real branch passes through the origin. Its projected Hessian is positive definite ($H = "diag"(2, 2)$, $Delta = -4 < 0$).

#example("tut_branching-3")

#drawing("tut_branching_transcritical",placement:none,width:98%,caption:[Left: transcritical crossing showing the primary line, both algebraically switched arms of $u = p$, and why a purely perpendicular predictor misses the branch. Right: level contours of $u^2 + p^2$ showing the isolated zero with negative projected-Hessian discriminant where branch switching is refused.]) <fig-tut_branching_transcritical>

Because $Delta lt.eq.slant 0$, #name("locate_branch_point") marks `bp.diagnostics.is_simple_bp == false` and #name("switch_branch") raises `ArgumentError` instead of fabricating a nonexistent branch (@thm-branch-cone).

*Compare plain continuation against deflated continuation on an isola.* Consider the factored problem $(u - 0.1 p) ((u - 2)^2 + (p - 1)^2 - 1 / 4) = 0$. Its analytic factorization proves that the circular isola centred at $(u, p) = (2, 1)$ of radius $1 / 2$ is strictly disconnected from the primary line $u = 0.1 p$. Local continuation from $(0, 0)$ traces only the primary line, whereas #name("deflated_continuation") (@Farrell2015; @Farrell2016, p. 4, Algorithm 2.1; @thm-deflation) launched from the single seed `[[0.0]]` across $p in {0, 0.4, 0.8, 1.0, 1.2, 1.6}$ uncovers every coexisting root.

#example("tut_branching-4")

#drawing("tut_branching_deflation",placement:none,width:98%,caption:[Left: original and deflated residuals at $p = 1$ illustrating how the shifted rank-one deflation pole repels Newton from $u_1 = 0.1$ toward the detached isola roots at $1.5$ and $2.5$. Right: number of coexisting roots found by plain continuation versus deflated continuation across $p$.]) <fig-tut_branching_deflation>

At $p = 1.0$, deflation uncovers all three coexisting roots $u in {0.1, 1.5, 2.5}$, locating the detached family cleanly (@fig-branching_isola).

*Hand off a discovered root to pseudo-arclength continuation.* Seed #name("PALC") directly from the largest deflated root `[maximum(br_roots_p1)]` at $p = 1.0$ and trace the closed circular loop around its exact left and right folds at $p = 0.5$ and $p = 1.5$.

#example("tut_branching-5")

#animation("tut_branching_anim",placement:none,width:98%,caption:[Four stages of global bifurcation discovery: deflated continuation locates the detached circular isola roots away from the primary line $u = 0.1 p$, and pseudo-arclength continuation then closes the full loop between folds at $p = 0.5$ and $p = 1.5$ (animated on the online tutorial page).]) <fig-tut_branching_anim>

Combining deflation for global discovery with pseudo-arclength continuation for smooth branch tracing recovers the complete bifurcation diagram cleanly.

*Checklist for branching and deflation.* Always check `bp.converged && bp.diagnostics.is_simple_bp` and the sign of `bp.diagnostics.discriminant` before calling #name("switch_branch"), confirm that `bp.diagnostics.unfolding_gamma` vanishes, pass `shift > 0` in #name("deflated_newton") and #name("deflated_continuation") to prevent runaway iterates, and supply all required `symmetry_maps` whenever the problem admits discrete symmetries.

#pagebreak(weak: true)
== Freezing symmetries and verifying nonlinear water waves <tutorial-waves>

*Freeze a continuous planar rotation.* Consider the rotating-wave system $Phi(x, y, p) = ((r^2 - p) x - 0.5 y, (r^2 - p) y + 0.5 x)$ with $r^2 = x^2 + y^2$, whose limit cycle $r^2 = p$ rotates at angular drift speed $c = 0.5$ under the generator $T(x, y) = (-y, x)$. Import `PhaseRotation` from `WaterWaveBase`, wrap the problem with #name("SymmetryFreezer") and #name("freeze_symmetry") (@Beyn2004; @Beyn2014a, pp. 105–107; @thm-freezing), and continue in $p$.

#example("tut_waves-1")

Freezing pins the phase $y = 0$, keeps $x^2 = p$ across the continuation, and recovers the exact drift speed $c = 0.5$ to machine precision.

*Unfold a separate conservative system with a first integral.* Next consider the strictly conservative planar field $Phi_H (x, y, p) = (y (r^2 - p), -x (r^2 - p))$, which satisfies $chevron.l nabla H, Phi_H chevron.r = 0$ identically for $H(x, y) = (x^2 + y^2) / 2$. Pin the phase $y = 0$ with an inactive #name("MonitorFunction") and unfold along $nabla H = (x, y)$ via #name("HamiltonianUnfolding") and #name("unfold_hamiltonian") (@Munoz-Almaraz2003, Section 3.2; @thm-unfolding).

#example("tut_waves-2")

The artificial unfolding parameter remains identically zero ($|alpha| = 0.0$) at every point of the branch, confirming @thm-unfolding.

*Separate three turning points on 96-mode periodic Whitham waves.* Discretize the nonlocal periodic Whitham equation $L phi + (3 / 4) phi^2 - c phi = B$ (@Whitham1967a; @Kalisch2017, Section 3.1; @Carter2023) on $N = 96$ cosine modes with $B = 0$ and track the crest-to-trough height, squared norm $V_2$, and zero-mean speed $tilde(c) = c - (3 / 2) w_0$.

#example("tut_waves-3")

#drawing("tut_waves_whitham",placement:none,width:98%,caption:[Left: Whitham periodic wave speed under the zero-Bernoulli convention versus the zero-mean frame showing distinct turning heights. Right: squared norm $V_2$ confirming the strict ordering of the three turning points from speed minimum to norm maximum to zero-mean speed maximum.]) <fig-tut_waves_whitham>

On 96 modes, #name("folds") refines the $B = 0$ speed minimum to $H = 0.6495$, $c = 0.76623$, while the first bracket endpoints of #name("turning_points") place the $V_2$ maximum near $H = 0.6656$ and the zero-mean $tilde(c)$ maximum near $H = 0.7087$ (compare the refined 128-mode and 1,024-mode values in @symmetries and @fig-whitham_stokes_waves).

*Continue deep-water Babenko–Stokes waves and test $d E = c d I$.* Discretize @eq-babenko-stokes (@Babenko1987a; @Stokes1847; @Deconinck2024) on $M = 56$ cosine modes, register `:energy`, `:momentum`, and a `:boundary` monitor at steepness $H / L = 0.095$, continue from a small-amplitude seed, and evaluate #name("energy_momentum_ratio") across the interior samples `3:(end - 1)` (@Longuet-Higgins1974a; @thm-lh).

#example("tut_waves-4")

#animation("tut_waves_anim",placement:none,width:98%,caption:[Four deep-water Babenko–Stokes waves along the continuation branch from gentle swell up to steepness $H / L = 0.095$, showing crest sharpening and trough flattening (animated on the online tutorial page).]) <fig-tut_waves_anim>

The branch reaches $H / L = 0.095$ at speed $c = 1.045533$, and the finite-difference ratio `dEdI` matches $c$ to $4.75 times 10^(-4)$ on the interior samples `3:(end - 1)` (the smaller error #number("stokesMaxRatioErr") in @symmetries differentiates the discrete energy and impulse directly along the stored continuation tangent rather than by finite differences between branch points).

*Verify the physical Bernoulli head and spectral tail decay.* Independently evaluate the physical surface velocity squared plus hydrostatic head across all collocation points on the final steep Stokes profile and inspect the highest retained Fourier mode $|w_M|$.

#example("tut_waves-5")

#drawing("tut_waves_bernoulli",placement:none,width:98%,caption:[Left: physical Bernoulli head variation across collocation nodes on the final steep Babenko–Stokes wave (spread $1.13 times 10^(-8)$). Right: exponential decay of all $56$ retained Fourier cosine amplitudes down to $5.71 times 10^(-11)$.]) <fig-tut_waves_bernoulli>

The Bernoulli head stays constant across the free surface to $1.13 times 10^(-8)$ while the highest retained cosine amplitude drops to $5.71 times 10^(-11)$, confirming both physical accuracy and spectral resolution.

*Checklist for nonlinear water-wave continuation.* Freeze a continuous symmetry with #name("freeze_symmetry") before checking #name("symmetry_slice_matrix") on the augmented state, verify that every conservative unfolding multiplier vanishes to solver tolerance, test physical invariants (`energy_momentum_ratio` via `r.dEds .- parameters(br) .* r.dIds`, Bernoulli head, and spectral tail) independently of the algebraic solver residual, and refine the grid before quoting continuum wave heights or turning speeds.
