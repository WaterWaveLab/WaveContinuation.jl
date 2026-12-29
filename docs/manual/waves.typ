// Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)
#import "/WaterWaveDocs/manual.typ": *
#pagebreak(weak: true)
= Symmetries, unfolding and water waves <symmetries>

Nonlinear water-wave equations carry two structural features that violate the generic nonsingularity assumptions of naive continuation: continuous symmetries (horizontal translation of travelling waves or phase rotation of complex envelopes) create an automatic null direction in $F_u$, and conservation laws (mass, momentum, or Hamiltonian energy) create a corresponding left null vector (cokernel) in $F_u^T$. This chapter proves the symmetry-freezing slice theorem, proves the conservative unfolding orthogonality theorem, derives the Longuet-Higgins variational branch law for periodic Stokes and solitary Euler waves, verifies the library on three classical water-wave families, and documents five confirmed corrections to published formulas.

== Freezing continuous symmetries and Hamiltonian unfolding

Consider an evolution equation $u_t = Phi(u, p)$ that is equivariant under a $k$-parameter Lie group action $g mapsto gamma(g) u$ with infinitesimal generators $T_1 (v), dots, T_k (v)$ ($T_j (v) = partial_(g_j) gamma(g) v |_(g = 0)$). Seeking a relative equilibrium $u(t) = gamma(g(t)) v$ with constant group velocities $c = (c_1, dots, c_k) in bb(R)^k$ converts $u_t = Phi(u, p)$ into the comoving equilibrium equation (@Rowley2003, p. 1260, Eq. (11); @Beyn2004; @Beyn2014a, pp. 105–107 in @Beyn2013):

$ Phi(v, p) - sum_(j = 1)^k c_j T_j (v) = 0. $ <eq-moving-frame>

For example, under right-travelling translation $(gamma(theta) v)(x) = v(x - theta)$, differentiating with respect to $theta$ gives $T(v) = -v_x$, so @eq-moving-frame becomes $Phi(v, p) + c v_x = 0$. To fix the continuous group orbit to a single representative, #name("SymmetryFreezer") appends the $k$ orthogonal phase-slice constraints

$ chevron.l v - v_"ref", T_i (v_"ref") chevron.r_Q = 0 quad (i = 1, dots, k), $ <eq-slice>

where $v_"ref"$ is a fixed (or periodically updated via #name("update_symmetry_reference")) template profile and $Q$ is a positive-definite inner-product weight.

#theorem[
  Let $v_0$ solve both @eq-moving-frame and the slice condition @eq-slice at $p_0$ with drift velocities $c_0$, let $v_"ref"$ be the template profile, let $T(v) in bb(R)^(n times k)$ collect the generator columns $T_1 (v), dots, T_k (v)$, and form the $k times k$ symmetry slice matrix $S_(i j) (v_0) = chevron.l T_j (v_0), T_i (v_"ref") chevron.r_Q$ returned by #name("symmetry_slice_matrix"). Assume that $T_1 (v_0), dots, T_k (v_0)$ are linearly independent and that the kernel of $A_0 = Phi_v (v_0, p_0) - sum_(j = 1)^k c_(0, j) D T_j (v_0)$ coincides exactly with $"span"{T_1 (v_0), dots, T_k (v_0)}$. Then the $(n + k) times (n + k)$ frozen Jacobian
  $ M_"freeze" = mat(A_0, -T(v_0); (Q T(v_"ref"))^T, 0) $ <eq-freeze-jac>
  is nonsingular if and only if $S(v_0)$ is nonsingular and no nontrivial linear combination of $T_1 (v_0), dots, T_k (v_0)$ lies in $"range"(A_0)$.
] <thm-freezing>

#proof[
  Suppose $M_"freeze" (delta v; delta c) = 0$, which reads $A_0 delta v - sum_(j = 1)^k delta c_j T_j (v_0) = 0$ and $(Q T(v_"ref"))^T delta v = 0$.

  *Step 1 (sufficiency).* Assume $S(v_0)$ is nonsingular and $"span"{T_1 (v_0), dots, T_k (v_0)} inter "range"(A_0) = {0}$. From $A_0 delta v = sum_(j = 1)^k delta c_j T_j (v_0)$, the right-hand side lies in both $"span"{T_j (v_0)}$ and $"range"(A_0)$, so it must vanish. Linear independence of $T_1 (v_0), dots, T_k (v_0)$ forces $delta c = 0$, leaving $A_0 delta v = 0$. By the kernel hypothesis, $ker(A_0) = "span"{T_1 (v_0), dots, T_k (v_0)}$, so $delta v = sum_(j = 1)^k alpha_j T_j (v_0)$ for some $alpha in bb(R)^k$. Substituting into the slice condition gives
  $ 0 = chevron.l delta v, T_i (v_"ref") chevron.r_Q = sum_(j = 1)^k chevron.l T_j (v_0), T_i (v_"ref") chevron.r_Q alpha_j = (S(v_0) alpha)_i. $
  Because $S(v_0)$ is nonsingular, $alpha = 0$ and hence $delta v = 0$. Thus $M_"freeze"$ is nonsingular.

  *Step 2 (necessity).* Conversely, if $S(v_0)$ is singular, choose $alpha != 0$ with $S(v_0) alpha = 0$ and set $delta v = sum_(j = 1)^k alpha_j T_j (v_0) != 0$. By the kernel hypothesis, $delta v in ker(A_0)$ so $A_0 delta v = 0$, and therefore $(delta v; 0)$ satisfies $M_"freeze" (delta v; 0) = 0$. Likewise, if some nonzero $sum_(j = 1)^k delta c_j T_j (v_0) = A_0 delta v_1$ lies in $"range"(A_0)$, then when $S(v_0)$ is nonsingular we may set $alpha = -S(v_0)^(-1) (Q T(v_"ref"))^T delta v_1$ and $delta v = delta v_1 + sum_(j = 1)^k alpha_j T_j (v_0)$, giving $A_0 delta v - T(v_0) delta c = 0$ and $(Q T(v_"ref"))^T delta v = 0$ with $(delta v; delta c) != 0$. Hence both conditions are necessary.
]

When the system additionally possesses $m$ smooth first integrals $H_1 (v), dots, H_m (v)$ with linearly independent gradients such that $Phi(v, p)$ and every generator $T_j (v)$ are tangent to the level sets of each $H_r$ ($chevron.l nabla H_r (v), Phi(v, p) chevron.r = 0$ and $chevron.l nabla H_r (v), T_j (v) chevron.r = 0$), the range of $A_0$ lies inside the orthogonal complement of $"span"{nabla H_r (v)}$, creating at least $m$ left rank deficiencies. Pairing $m$ unfolding parameters $lambda = (lambda_1, dots, lambda_m)$ along $nabla H_r (v)$ with $m$ matching transverse constraints (@Munoz-Almaraz2003, Section 3.2, p. 9, Eq. (3.12) and Lemma 6; Galán-Vioque and Vanderbauwhede in @Krauskopf2007, p. 273, Eq. (9.2)) restores regularity via #name("HamiltonianUnfolding") and #name("unfold_hamiltonian"):

$ Phi(v, p) - sum_(j = 1)^k c_j T_j (v) + sum_(r = 1)^m lambda_r nabla H_r (v) = 0. $ <eq-unfolding>

#theorem[
  Suppose $Phi(v, p)$ and $T_1 (v), dots, T_k (v)$ satisfy the conservation orthogonality conditions $chevron.l nabla H_r (v), Phi(v, p) chevron.r = 0$ and $chevron.l nabla H_r (v), T_j (v) chevron.r = 0$ for all $1 lt.eq.slant r lt.eq.slant m$ and $1 lt.eq.slant j lt.eq.slant k$. If the gradients $nabla H_1 (v), dots, nabla H_m (v)$ are linearly independent at a solution $(v, c, lambda, p)$ of @eq-unfolding, then necessarily $lambda_1 = dots = lambda_m = 0$, so every solution of the unfolded system @eq-unfolding is an exact solution of the physical system @eq-moving-frame.
] <thm-unfolding>

#proof[
  Take the Euclidean inner product of @eq-unfolding with $nabla H_s (v)$ for each $s = 1, dots, m$:
  $ chevron.l nabla H_s (v), Phi(v, p) chevron.r - sum_(j = 1)^k c_j chevron.l nabla H_s (v), T_j (v) chevron.r + sum_(r = 1)^m lambda_r chevron.l nabla H_s (v), nabla H_r (v) chevron.r = 0. $
  By the conservation orthogonality assumptions, the first two terms vanish identically for every $s$, leaving the homogeneous Gram linear system
  $ sum_(r = 1)^m G_(s r) lambda_r = 0, quad G_(s r) = chevron.l nabla H_s (v), nabla H_r (v) chevron.r. $
  Because the vectors $nabla H_1 (v), dots, nabla H_m (v)$ are linearly independent, their Gram matrix $G$ is symmetric positive definite: for any nonzero $lambda in bb(R)^m$, $lambda^T G lambda = norm(sum_(r = 1)^m lambda_r nabla H_r (v))_2^2 > 0$. Consequently $G lambda = 0$ implies $lambda = 0$ identically, and substituting $lambda = 0$ back into @eq-unfolding recovers @eq-moving-frame.
]

== Variational branch laws and nonlinear water-wave benchmarks

A powerful independent check on any computed steady water-wave branch is the differential relation linking total wave energy $E$, impulse $I$, circulation $Gamma$, and propagation speed $c$ (@Longuet-Higgins1974a, pp. 5–6, Eqs. (3.6)–(3.7); @Longuet-Higgins1974; @Saffman1985; @Deconinck2024, p. A2-8). We prove this identity directly from the conformal Babenko equations.

#theorem[
  Consider a smooth one-parameter family of steady irrotational gravity waves $(y(alpha; s), c(s))$ with unit density ($rho = 1$) and gravitational acceleration $g > 0$.
  + *Periodic deep-water Babenko–Stokes waves* (@Babenko1987a, pp. 1034–1035; @Stokes1847; @Stokes1880): let $y(alpha; s)$ be $2 pi$-periodic with $K$ denoting the self-adjoint Fourier multiplier $|k|$ and angle brackets $chevron.l dot chevron.r$ denoting the conformal average over $[0, 2 pi]$, solving
    $ c^2 K y - g y - frac(g, 2) K(y^2) - g y K y = 0. $ <eq-babenko-stokes>
    Define mean impulse $I = c chevron.l y K y chevron.r$, mean kinetic energy $T = c I / 2$, mean potential energy $V = (g / 2) chevron.l y^2 (1 + K y) chevron.r$, and total energy $E = T + V$. Along the family,
    $ frac(d E, d s) = c frac(d I, d s). $ <eq-lh-stokes>
  + *Solitary Babenko Euler waves* (@Clamond2013, p. 36, Eq. (2.5); @Dutykh2013b, pp. 88–89): in dimensionless units $d = 1$, $g = 1$ with Froude number $F$ and self-adjoint multiplier $C(k) = k coth(k)$ ($C(0) = 1$) acting on smoothly decaying profiles $eta(alpha; s)$ over $bb(R)$, let $eta$ solve
    $ F^2 C eta - eta - frac(1, 2) C(eta^2) - eta C eta = 0. $ <eq-babenko-solitary>
    Define the impulse–circulation difference $P_s = I - Gamma = F integral_(-oo)^oo eta C eta d alpha$, kinetic energy $T = F P_s / 2$, potential energy $V = (1 / 2) integral_(-oo)^oo eta^2 (1 + C eta) d alpha$, and $E = T + V$. Along the family,
    $ frac(d E, d s) = F frac(d (I - Gamma), d s). $ <eq-lh-solitary>
] <thm-lh>

#proof[
  Denote differentiation with respect to the branch parameter $s$ by a dot (for example $dot(y) = d y / d s$). Both parts follow the same variational identity using the symmetry of the linear Fourier multiplier.

  *Part 1 (periodic deep-water Stokes waves).* Differentiating $T = (1 / 2) c^2 chevron.l y K y chevron.r$ and $I = c chevron.l y K y chevron.r$ gives
  $ dot(T) = c dot(c) chevron.l y K y chevron.r + c^2 chevron.l dot(y) K y chevron.r, quad c dot(I) = c dot(c) chevron.l y K y chevron.r + 2 c^2 chevron.l dot(y) K y chevron.r, $
  where we used self-adjointness $chevron.l y K dot(y) chevron.r = chevron.l dot(y) K y chevron.r$. Subtracting the two identities yields
  $ dot(T) - c dot(I) = -c^2 chevron.l dot(y) K y chevron.r. $
  Next, differentiate $V = (g / 2) chevron.l y^2 + y^2 K y chevron.r$:
  $ dot(V) = g chevron.l y dot(y) chevron.r + g chevron.l y dot(y) K y chevron.r + frac(g, 2) chevron.l y^2 K dot(y) chevron.r. $
  Using self-adjointness of $K$ on the last term gives $chevron.l y^2 K dot(y) chevron.r = chevron.l K(y^2) dot(y) chevron.r$, so
  $ dot(V) = chevron.l dot(y), g y + g y K y + frac(g, 2) K(y^2) chevron.r. $
  Adding $dot(T) - c dot(I)$ and $dot(V)$ produces
  $ dot(E) - c dot(I) = dot(T) + dot(V) - c dot(I) = -chevron.l dot(y), c^2 K y - g y - frac(g, 2) K(y^2) - g y K y chevron.r = 0, $
  because the expression inside the right slot vanishes identically by @eq-babenko-stokes. This proves @eq-lh-stokes.

  *Part 2 (solitary Babenko Euler waves).* Replace the conformal average $chevron.l dot chevron.r$ by the integral over $bb(R)$, replace $c$ by $F$, set $g = 1$, and replace $K$ by the self-adjoint operator $C$. Differentiating $T = (1 / 2) F^2 integral eta C eta d alpha$ and $P_s = F integral eta C eta d alpha$ yields $dot(T) - F dot(P)_s = -F^2 integral dot(eta) C eta d alpha$. Differentiating $V = (1 / 2) integral (eta^2 + eta^2 C eta) d alpha$ and invoking self-adjointness $integral eta^2 C dot(eta) d alpha = integral C(eta^2) dot(eta) d alpha$ gives
  $ dot(V) = integral dot(eta) (eta + eta C eta + frac(1, 2) C(eta^2)) d alpha. $
  Summing yields
  $ dot(E) - F dot(P)_s = -integral dot(eta) (F^2 C eta - eta - frac(1, 2) C(eta^2) - eta C eta) d alpha = 0 $
  by @eq-babenko-solitary. Because $P_s = I - Gamma$ in unit depth (@Longuet-Higgins1974a, p. 5, Eq. (3.6), $delta E = c (delta I - h delta Gamma)$, and p. 6, Eq. (3.7); @Dutykh2013b, pp. 88–89), this establishes @eq-lh-solitary.
]

The routine #name("energy_momentum_ratio") returns finite-difference estimates `dEds`, `dIds`, and `dEdI` via three-point Lagrange stencils along discrete samples of a #name("WaveBranch") (use `dEds - c dIds` directly wherever $d I / d s$ approaches zero, noting that finite-difference accuracy depends on branch step size, as illustrated in @tutorial-waves), while #name("turning_points") locates folds in speed, energy, or any monitor via #name("branch_derivative"). Three benchmark wave families verify the continuation stack against independent physical targets (with the Euler variational errors below computed by differentiating the discrete energy and impulse directly along the stored continuation tangent), as plotted in @fig-whitham_stokes_waves and summarized in the table below.

*Nonlocal periodic Whitham waves (128 cosine modes).* Continuing the integrated equation $L phi + (3 / 4) phi^2 - c phi = B$ with dispersion multiplier $m(k) = sqrt(tanh(k) / k)$ (@Whitham1967a, pp. 22–23; @Kalisch2017, Section 3.1; @Carter2023, pp. 904–905; @Ehrnstrom2023, p. 159) separates three distinct turning points on 128 cosine modes. Along the $B = 0$ family, wave speed reaches a minimum at $H = #number("whithamHMin")$, $c = #number("whithamCMin")$, while the normalized squared norm $V_2 = 2 chevron.l phi^2 chevron.r = integral_(-pi)^pi phi^2 d x / pi$ peaks separately at $H = #number("whithamHV2Max")$. Shifting any $B = 0$ wave to zero mean $macron(phi) = 0$ preserves crest-to-trough height $H$ while transforming its speed to $tilde(c) = c - (3 / 2) macron(phi)$, which reaches a distinct maximum $tilde(c) = #number("whithamCTildeMax")$ at $H = #number("whithamHCTildeMax")$ on 128 modes. Independent refinement at 256, 512, and 1,024 modes confirms that these three discrete heights converge smoothly toward $0.649808$, $0.671640$, and $0.699661$ as the steepening crest approaches the $|x|^(1 / 2)$ cusp (the 128-mode third-turn interpolant has residual #number("whithamRefinedResidual") on 256 midpoint nodes).

*Deep-water periodic Babenko–Stokes waves.* Continuing @eq-babenko-stokes on $M = 48$ cosine modes (@Babenko1987a; @Deconinck2024) reaches steepness $H / L = 0.10$ at speed $c = #number("stokesSpeedAt010")$ and verifies the discrete tangent identity @eq-lh-stokes to $|d E / d I - c| lt.eq.slant #number("stokesMaxRatioErr")$. At the steeper endpoint $H / L = 0.105$, the physical Bernoulli surface spread sampled across 1,025 conformal points (including crest and trough) drops from #number("stokesBernoulliSpreadM48") at $M = 48$ to #number("stokesBernoulliSpread") upon refining to $M = #number("stokesBernoulliModes")$ modes.

*Solitary Babenko Euler waves.* Continuing the raw conformal equation @eq-babenko-solitary on half-length $L_c = 16$ with $N = 96$ modes (@Clamond2013, p. 37, Table 1; @Dutykh2013b; @Tanaka1986; @Maklakov2002; @Starr1947; @Longuet-Higgins1996) verifies the discrete tangent identity @eq-lh-solitary to $|d E / d (I - Gamma) - F| lt.eq.slant #number("solitaryRatioErr")$ and reaches crest elevation $#number("solitaryCrestN96")$ at the reference Froude number $F = 1.274236297977903$. Refining that crest section at $L_c = 16$ to $N = #number("solitaryCrestModes")$ modes sharpens the elevation to $eta(0) / d = #number("solitaryCrestCD2013")$, matching Table 1 of @Clamond2013 ($0.681965667387$) to ten digits. Note that the tangent checks #number("stokesMaxRatioErr") and #number("solitaryRatioErr") verify algebraic consistency of the discrete equations along each branch rather than spatial discretization error.

#drawing("whitham_stokes_waves", placement: none, width: 100%, caption: [Left: the three distinct 128-mode turning points on $2 pi$-periodic Whitham waves, separating the $B = 0$ minimum speed ($c = #number("whithamCMin")$) and maximum $V_2$ ($H = #number("whithamHV2Max")$) from the zero-mean speed maximum ($tilde(c) = c - (3 / 2) macron(phi) = #number("whithamCTildeMax")$). Right: three $B = 0$ Whitham profiles sharpening toward the $|x|^(1/2)$ cusp alongside the maximum discrete tangent errors in @eq-lh-stokes (#number("stokesMaxRatioErr")) and @eq-lh-solitary (#number("solitaryRatioErr")).]) <fig-whitham_stokes_waves>

#numbers-table("waves_table")

== Verified corrections to published formulas <corrections>

While deriving and checking every formula directly against the printed pages of the primary sources in the library, five concrete typographical or algebraic errors were confirmed independently. They are recorded here with exact printed locators so that future readers and solvers do not inherit them.

*Missing minus sign in the large-step limit of @ADijkstra2014, Section 3.1.2, p. 13, Eqs. (3.14)–(3.15b).* For the implicit–explicit time-stepper fixed-point residual $G(u) - u = (M - T L)^(-1) T (N + L) u$ in Eq. (3.14), assuming $L$ is invertible, taking the large-step limit $T arrow.r oo$ gives
$ (M - T L)^(-1) T = (M / T - L)^(-1) arrow.r -L^(-1). $
Both Eq. (3.15a) ($G(u) - u tilde.op L^(-1) (N + L) u$) and Eq. (3.15b) ($G_u - I tilde.op L^(-1) (N_u + L)$) omit this leading minus sign; the true large-$T$ limits are $-L^(-1) (N + L) u$ and $-L^(-1) (N_u + L)$.

*Omitted first-order term and missing factor of two in @Vannucci1998, Section 2.5, pp. 1371–1372, Eqs. (26)–(32).* For the quadratic tangent stiffness $A(a) V = L V + 2 Q(u(a), V)$ obtained from Eq. (27) of @Vannucci1998, matching powers of $a^k$ in $A(a) V(a) = mu(a) f$ yields $A_0 V_k = mu_k f - 2 sum_(j = 1)^k Q(u_j, V_(k - j))$, as proved in @thm-vannucci. Printed Eq. (31) on p. 1372 retains $mu_1 f$ at order $k = 1$ while omitting $-2 Q(u_1, V_0)$, and drops the factor $2$ inside the $k gt.eq.slant 2$ convolution sum. On the scalar fold $u^2 - p = 0$, @eq-vannucci-exact yields the true linear slope $mu_1 = u_1 / u_0$, whereas the printed formula forces $mu_1 = 0$ and misses the fold.

*Energy density, sign of $d'(c)$, and inverted cusp crest in @Kalisch2017, Section 3.1, preprint pp. 10 and 12 (journal pp. 8 and 10, Eqs. (3.3)–(3.4)).* Above Eq. (9) on p. 10 of the preprint of @Kalisch2017, the printed energy density differentiates to $3 phi^2 / 2 - 2 L phi$ instead of the required $L phi + (3 / 4) phi^2$ (@Carter2023, pp. 904–905, Eqs. (1)–(5)). For the true functionals $cal(H) = integral (phi L phi / 2 + phi^3 / 4) d x$ and $V = integral phi^2 / 2 d x$ over one period, differentiating $cal(H) - c V$ along a branch yields $(cal(H) - c V)' (c) = -V + B (integral phi)'$, which equals $-V$ whenever $B = 0$ or the mean is fixed, opposite in sign to the printed $d'(c) = +V(phi)$ in Eq. (10). Furthermore, three occurrences in the prose immediately following Eq. (11) on p. 12 print the limiting crest height as $phi = (3 / 2) c$ instead of the true value $phi = (2 / 3) c$ where $(3 / 4) (phi - 2 c / 3)^2 = c^2 / 3 + B - L phi$ vanishes.

*Tail dispersion product in @Clamond2013, Section 3, p. 36, Eq. (3.1b).* The Babenko solitary-wave equations (2.5)–(2.6) on p. 36 of @Clamond2013 carry the correct signs, but the initial-guess tail dispersion relation in Eq. (3.1b) prints the product $F^2 = tan(kappa d) kappa d$ instead of the quotient $F^2 = tan(kappa d) / (kappa d)$. Substituting a decaying exponential tail $exp(-kappa |alpha|)$ into the linearized Babenko equation yields $F^2 kappa d cot(kappa d) = 1$, matching @Dutykh2013b, p. 90, Eq. (3.3).

*Trough coordinate inversion in @Clamond2018b, Section 5.3, p. 502, Eq. (5.5).* In the finite-depth periodic Petviashvili renormalization Eq. (5.5), the trough position is printed twice as $k / pi$ instead of the reciprocal $pi / k$. The linear seed Eq. (5.6a) uses $cos(k alpha)$ and Section 5.4, p. 503, Eqs. (5.10)–(5.12), explicitly evaluate the crest at $alpha = 0$ and the trough at $alpha = pi / k$.

#pagebreak(weak: true)
= Canonical formulations and models <models>

Every mathematical formulation implemented or benchmarked in `WaveContinuation` is catalogued below with its exact equation, symbols and units, assumptions, domain of use, conserved quantities, analytical benchmarks, primary references, and ready-to-run Julia invocation. The same entries power the online model catalogue.

#model("palc-bordered")
#model("anm-pade")
#model("folds-branching")
#model("deflation")
#model("symmetry-unfolding")
#model("babenko-stokes")
#model("whitham-nonlocal")
#model("solitary-euler-dispersive")
