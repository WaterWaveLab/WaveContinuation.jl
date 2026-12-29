// Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)
#import "/WaterWaveDocs/manual.typ": *
#pagebreak(weak: true)
= Predictor–corrector continuation <palc>

Once bordered systems can be solved reliably through rank-one singularities of $F_u$, tracing a one-dimensional solution curve $F(u, p) = 0$ reduces to choosing a metric, predicting along the oriented unit tangent, correcting back onto the manifold, adapting the step size, and locating events. This chapter establishes the mathematical properties of pseudo-arclength and Moore–Penrose correctors, details the adaptive step-size controllers and event ordering, and reports measured accuracy on the Bratu benchmark and across four floating-point precisions.

== Metrics, tangents, and minimum-norm correction

Equip the augmented state–parameter space $z = (u, p) in bb(R)^(n + 1)$ with a symmetric positive-definite metric matrix $W = "diag"(W_u, w_p)$ (`EuclideanMetric` for $W = I$ or `WeightedMetric` for arbitrary positive weights), defining the inner product $chevron.l z_1, z_2 chevron.r_W = z_1^T W z_2$ and norm $norm(z)_W = sqrt(chevron.l z comma z chevron.r_W)$ via #name("metric_dot") and #name("metric_norm"). At a regular point $z_0 = (u_0, p_0)$ where $J_0 = [F_u (z_0), F_p (z_0)]$ has full row rank $n$, the unit tangent $t_0 = (t_u, t_p) in bb(R)^(n + 1)$ is determined up to sign by $J_0 t_0 = 0$ and $t_0^T W t_0 = 1$. Given a reference direction $t_"prev"$ that is not $W$-orthogonal to $ker(J_0)$ (for example, the previous tangent along a smooth curve, or a transverse coordinate row when starting directly at a fold), solving the nonsingular bordered system

$ mat(F_u (z_0), F_p (z_0); (W_u t_"prev,u")^T, w_p t_"prev,p") mat(tilde(t)_u; tilde(t)_p) = mat(0; 1) $ <eq-tangent>

and normalizing $t_0 = tilde(t) / norm(tilde(t))_W$ selects the unique smooth orientation satisfying $chevron.l t_0, t_"prev" chevron.r_W > 0$, following @Keller1986, pp. 66–68, and @Dankowicz2013, Section 12.1. Every accepted tangent is verified against both linear-solver convergence and the scaled defect $norm(J_0 t_0)_oo$.

From the tangent predictor $z^((0)) = z_0 + h t_0$, two classical correctors project $z^((0))$ back onto $F(z) = 0$.

*Pseudo-arclength correction* (#name("PseudoArclengthCorrector"), @Keller1986, pp. 66–68): solve the fixed-hyperplane system $F(z) = 0$ and $chevron.l t_0, z - z^((0)) chevron.r_W = 0$ by Newton's method, iterating $J(z^((k))) Delta z^((k)) = -F(z^((k)))$ and $t_0^T W Delta z^((k)) = -t_0^T W (z^((k)) - z^((0)))$.

*Moore–Penrose correction* (#name("MoorePenroseCorrector"), @Allgower2003, Sections 3.2–3.3, pp. 18–22): update the border row at every iterate to the current tangent $t^((k))$ satisfying $J(z^((k))) t^((k)) = 0$, solving $J(z^((k))) Delta z^((k)) = -F(z^((k)))$ and $(t^((k)))^T W Delta z^((k)) = 0$.

#proposition[
  At any iterate $z$ where $J = J(z) in bb(R)^(n times (n + 1))$ has full row rank $n$ and $t in ker(J) backslash {0}$, the unique solution $Delta z$ of the Moore–Penrose bordered system
  $ J Delta z = -F(z), quad t^T W Delta z = 0 $
  minimizes the $W$-norm $norm(Delta z)_W$ over all solutions of the linearized equation $J Delta z = -F(z)$ and equals $-J_W^+ F(z)$, where $J_W^+ = W^(-1) J^T (J W^(-1) J^T)^(-1)$ is the weighted Moore–Penrose pseudoinverse.
] <thm-mp>

#proof[
  Let $Delta z^*$ denote the bordered solution satisfying $J Delta z^* = -F(z)$ and $t^T W Delta z^* = 0$, which exists and is unique because $J$ has rank $n$ and $ker(J) = "span"{t}$ while $t^T W t > 0$.

  *Step 1 (characterizing all linearized steps).* Let $Delta z$ be any vector satisfying $J Delta z = -F(z)$. Then $J (Delta z - Delta z^*) = 0$, so $Delta z - Delta z^* in ker(J) = "span"{t}$. Hence there exists a unique scalar $alpha in bb(R)$ such that $Delta z = Delta z^* + alpha t$.

  *Step 2 (Pythagorean decomposition in the $W$-metric).* Expanding the squared $W$-norm gives
  $ norm(Delta z)_W^2 = norm(Delta z^* + alpha t)_W^2 = norm(Delta z^*)_W^2 + 2 alpha (t^T W Delta z^*) + alpha^2 norm(t)_W^2. $
  Because $t^T W Delta z^* = 0$ and $norm(t)_W^2 > 0$, the cross term vanishes and $norm(Delta z)_W^2 = norm(Delta z^*)_W^2 + alpha^2 norm(t)_W^2 gt.eq.slant norm(Delta z^*)_W^2$, with equality if and only if $alpha = 0$. Therefore $Delta z^*$ is the unique $W$-minimum-norm solution.

  *Step 3 (explicit pseudoinverse identity).* Because $J$ has full row rank $n$ and $W$ is symmetric positive definite, $J W^(-1) J^T in bb(R)^(n times n)$ is symmetric positive definite and invertible. Define $Delta z_"mp" = -W^(-1) J^T (J W^(-1) J^T)^(-1) F(z)$. Direct multiplication shows $J Delta z_"mp" = -(J W^(-1) J^T)(J W^(-1) J^T)^(-1) F(z) = -F(z)$, and transposing $J t = 0$ gives
  $ t^T W Delta z_"mp" = -(J t)^T (J W^(-1) J^T)^(-1) F(z) = 0. $
  By uniqueness of the bordered solution, $Delta z^* = Delta z_"mp" = -J_W^+ F(z)$.
]

== Step-size adaptation, events, and precision ladder

Step lengths $h$ adapt to local curvature and Newton convergence through four pluggable controllers. The default #name("ContentController") (@Govaerts2000, p. 41) grows $h$ when Newton converges within `fast_iters` iterations, holds on slower convergence, and shrinks on failure. Alternatives are #name("AutoController") (@Doedel1991; @Govaerts2000, pp. 41–42), #name("AllgowerGeorgController") (contraction-rate and angle control from @Allgower2003, Chapter 6), and #name("CocoAtlasController") (tangent-angle and secant-distance control from @Dankowicz2013, Chapter 12).

During each accepted step from $z_k$ to $z_(k + 1)$, #name("continue_branch") collects every crossing of registered monitors (`:boundary`, `:terminal`, `:special`), online folds (`:LP`), and branch points (`:BP`) along the traversed segment and orders them by arclength (@Dankowicz2013, Chapter 15). Non-stopping events (`:special`, `:LP`, `:BP`) occurring before or at the earliest stopping event are recorded first. Between competing stopping events, `:terminal` takes precedence on ties (preserving the unrefined endpoint marked `valid = false`), while `:boundary` refines the exact boundary crossing and checks convergence before marking the endpoint valid. Starting outside `parameter_bounds`, or starting on a boundary directed strictly outward, stops cleanly without stepping outside the domain.

To verify both spatial convergence and factorization counts under matched endpoint settings, consider the one-dimensional Bratu equation $u'' + lambda e^u = 0$ on $[0, 1]$ with $u(0) = u(1) = 0$ discretized by centered second-order finite differences on $N$ equal intervals. Rescaling @Boyd2003a, p. 194, Eqs. (15)–(18) (written on $[-1, 1]$) by a factor of four places the exact continuum fold at $lambda_c = 8 q^2 "sech"^2 (q) = #number("bratuExactLoad")$, where $q$ solves $q tanh(q) = 1$. Continuing to endpoint amplitude $u(1/2) = 2$ at tolerance $10^(-9)$ with state weight $1 / N$, PALC step cap $0.0375$, and order-twenty ANM (`pade = false`, with Newton endpoint polish) halves the grid spacing three times across four meshes ($N = 16, 32, 64, 128$) and cuts the discrete fold error by $4.00$ at every doubling (with fold center value $u(1/2)$ listed in the table below), while counting #number("bratuAnmFactors") ANM factorizations against #number("bratuPalcFactors") PALC factorizations at $N = 64$ (counts exclude auxiliary event-refinement and condition-estimate work).

#numbers-table("bratu_table")

Because every core routine is parametric in the element type `T <: AbstractFloat`, the same continuation and fold-refinement code runs across `Float32`, `Float64`, `Double64`, and 256-bit `BigFloat` simply by supplying initial data in the target type. The table below measures minimal-bordered fold refinement (defined in @singularities) on the coupled system $(x^2 + y^2 - p, y - x^2) = 0$, whose exact quadratic fold lies at $(x^*, y^*, p^*) = (0, 0, 0)$ (where tiny residuals scale quadratically with state error, producing sub-epsilon residuals at the exact origin).

#numbers-table("precision_table")

#pagebreak(weak: true)
= High-order asymptotic numerical continuation <anm>

Predictor–corrector methods re-factorize the bordered Jacobian at every Newton iteration and every continuation step. Asymptotic numerical continuation (@Cochelin1994, @Cochelin1994a, @Najah1998, @Elhage-Hussein2000) instead builds a high-order polynomial or rational representation of an entire solution arc around $z_0$ using a *single* bordered matrix factorization at $z_0$ for all coefficient assembly, often needing far fewer matrix factorizations than fixed-cap stepping on smooth analytic branches. This chapter proves the native jet-projection recurrence (which avoids manual quadratic recasting), proves the Gram–Schmidt simultaneous vector Padé construction with conservative zero-exclusion guards, and proves the corrected Vannucci bifurcation indicator.

== Native Taylor jet projection without manual recasting

Expand the exact analytic branch around a regular point $z_0 = (u_0, p_0)$ in powers of the scalar tangent coordinate $a = chevron.l t_0, z(a) - z_0 chevron.r_W$:

$ z(a) = (u(a), p(a)) = z_0 + sum_(k = 1)^P z_k a^k + O(a^(P + 1)), quad z_1 = t_0, quad chevron.l t_0, z_k chevron.r_W = 0 space (k gt.eq.slant 2). $ <eq-anm-series>

Classical ANM implementations require rewriting non-polynomial nonlinearities (such as $e^u$, $sqrt(1 + u^2)$, or $tanh(k)$) into quadratic auxiliary systems (@Potier-Ferry1997, @Karkar2012). In `WaveContinuation`, the lightweight truncated power-series type #name("ContinuationJet") propagates Taylor coefficients directly through any analytic Julia residual written with compatible scalar operations, using the exact Cauchy product, division, exponential, logarithm, and trigonometric recurrences of @Hairer1993a, pp. 48–49, Eqs. (8.20a)–(8.20g), together with their hyperbolic analogues. The following theorem shows how to extract the order-$k$ right-hand side cleanly with a single jet evaluation.

#theorem[
  Let $F : bb(R)^(n + 1) arrow.r bb(R)^n$ be real analytic near a regular solution $z_0$ ($F(z_0) = 0$, $J_0 = [F_u (z_0), F_p (z_0)]$ of rank $n$), and suppose the Taylor coefficients $z_0, z_1, dots, z_(k - 1)$ ($k gt.eq.slant 2$) have already been determined so that $[a^j] F(z(a)) = 0$ for $0 lt.eq.slant j lt.eq.slant k - 1$. Define the truncated partial series
  $ hat(z)^((k - 1)) (a) = sum_(j = 0)^(k - 1) z_j a^j $
  with zero $a^k$ coefficient, and let $r_k = [a^k] F(hat(z)^((k - 1)) (a))$ be the $k$-th Taylor coefficient of $F$ evaluated on $hat(z)^((k - 1)) (a)$. Then the next coefficient $z_k = (u_k, p_k)$ is the unique solution of the constant-matrix bordered linear system
  $ mat(F_u (z_0), F_p (z_0); (W_u t_(0, u))^T, w_p t_(0, p)) mat(u_k; p_k) = mat(-r_k; 0). $ <eq-anm-rec>
] <thm-jet-anm>

#proof[
  Write $z(a) = hat(z)^((k - 1)) (a) + z_k a^k + O(a^(k + 1))$ as a formal power series in $a$.

  *Step 1 (Taylor expansion of the composite map).* Because $F$ is analytic near $z_0 = hat(z)^((k - 1)) (0)$, expanding $F(hat(z)^((k - 1)) (a) + delta(a))$ around $hat(z)^((k - 1)) (a)$ with $delta(a) = z_k a^k + O(a^(k + 1))$ gives
  $ F(z(a)) = F(hat(z)^((k - 1)) (a)) + J(hat(z)^((k - 1)) (a)) delta(a) + sum_(m gt.eq.slant 2) frac(1, m!) D^m F(hat(z)^((k - 1)) (a)) [delta(a), dots, delta(a)]. $

  *Step 2 (extracting the coefficient of $a^k$).* Because $delta(a) = O(a^k)$ and $k gt.eq.slant 2$, every nonlinear term with $m gt.eq.slant 2$ satisfies $D^m F[delta(a), dots, delta(a)] = O(a^(m k)) = O(a^(2 k)) = O(a^(k + 2))$, so it contributes nothing to $[a^k] F(z(a))$. In the linear term, expanding $J(hat(z)^((k - 1)) (a)) = J(z_0) + O(a)$ shows that
  $ J(hat(z)^((k - 1)) (a)) delta(a) = J(z_0) z_k a^k + O(a^(k + 1)). $
  Matching the coefficient of $a^k$ on both sides yields $[a^k] F(z(a)) = r_k + J(z_0) z_k$.

  *Step 3 (orthogonality and uniqueness).* Setting $[a^k] F(z(a)) = 0$ gives $J(z_0) z_k = -r_k$. Expanding the parametrization condition $a = chevron.l t_0, z(a) - z_0 chevron.r_W = sum_(j = 1)^P chevron.l t_0, z_j chevron.r_W a^j + O(a^(P + 1))$ gives $chevron.l t_0, z_1 chevron.r_W = 1$ and $chevron.l t_0, z_k chevron.r_W = 0$ for every $k gt.eq.slant 2$, which is the bottom row of @eq-anm-rec. Because $J(z_0)$ has rank $n$, $ker(J(z_0)) = "span"{t_0}$, and $t_0^T W t_0 = 1 != 0$, the bordered matrix in @eq-anm-rec is nonsingular and independent of $k$. Equivalently, factoring once with any transverse border row and projecting each provisional solution $v mapsto v - t_0 chevron.l t_0, v chevron.r_W$ preserves $J_0 v = -r_k$ and determines all coefficients $k = 2, dots, P$ from one factorization.
]

== Simultaneous vector Padé approximants and real-pole guards

The infinite Taylor series @eq-anm-series diverges beyond its radius of convergence $rho$ set by the nearest singularity in the complex $a$-plane (such as a negative real pole or a complex conjugate branch point). Following @Cochelin1994a, @Najah1998, p. 34, Eqs. (6)–(8), and pp. 47–48, and @Elhage-Hussein2000, p. 6984, Eqs. (5)–(7), and pp. 6997–6998, #name("vector_pade") builds a rational approximant sharing a single scalar denominator $D(a) = 1 + d_1 a + dots + d_(P - 1) a^(P - 1)$ across all $n + 1$ components of $z(a)$:

$ Z(a) = z_0 + frac(1, D(a)) sum_(k = 1)^(P - 1) N_k a^k, quad N_k = sum_(j = 0)^(k - 1) d_j z_(k - j) space (d_0 = 1). $ <eq-vpade>

#theorem[
  Let $z_1, dots, z_P in bb(R)^(n + 1)$ be the positive-order Taylor coefficients of @eq-anm-series, and suppose $z_1, dots, z_(P - 1)$ are linearly independent in the $W$-inner product. Let $q_1, dots, q_(P - 1)$ be the Gram–Schmidt $W$-orthonormal basis of $"span"{z_1, dots, z_(P - 1)}$ with upper-triangular coefficients $R_(i j) = chevron.l q_i, z_j chevron.r_W$ ($1 lt.eq.slant i lt.eq.slant j lt.eq.slant P - 1$), and let $r_(i P) = chevron.l q_i, z_P chevron.r_W$. Solve the upper-triangular system
  $ sum_(j = i)^(P - 1) R_(i j) c_j = -r_(i P) quad (i = P - 1, dots, 1) $
  and set $d_j = c_(P - j)$ for $j = 1, dots, P - 1$. Then near $a = 0$:
  + The rational curve $Z(a)$ in @eq-vpade matches the Taylor expansion $z(a)$ identically through degree $P - 1$, that is, $Z(a) - z(a) = O(a^P)$.
  + The vector $D(a) (z(a) - z_0)$ has degree-$P$ coefficient equal to the $W$-orthogonal residual $z_P - Pi_(P - 1) z_P$, which vanishes identically whenever $z_P in "span"{z_1, dots, z_(P - 1)}$, giving exact $O(a^(P + 1))$ agreement.
] <thm-vector-pade>

#proof[
  Write $D(a) = 1 + sum_(j = 1)^(P - 1) d_j a^j$ with $d_0 = 1$, and multiply $z(a) - z_0 = sum_(m = 1)^P z_m a^m + O(a^(P + 1))$ by $D(a)$.

  *Step 1 (agreement through degree $P - 1$).* Collecting powers of $a$ up to degree $P - 1$ gives
  $ D(a) (z(a) - z_0) = sum_(k = 1)^(P - 1) (sum_(j = 0)^(k - 1) d_j z_(k - j)) a^k + (z_P + sum_(j = 1)^(P - 1) d_j z_(P - j)) a^P + O(a^(P + 1)). $
  By definition of $N_k$ in @eq-vpade, the polynomial numerator matches the first $P - 1$ terms identically. Dividing by $D(a)$ (with $D(0) = 1$) gives
  $ Z(a) - z(a) = -frac(1, D(a)) (z_P + sum_(j = 1)^(P - 1) d_j z_(P - j)) a^P + O(a^(P + 1)), $
  which proves $Z(a) - z(a) = O(a^P)$.

  *Step 2 (projection of the degree-$P$ error).* Substituting $d_j = c_(P - j)$ rewrites the degree-$P$ coefficient as
  $ e_P = z_P + sum_(m = 1)^(P - 1) c_m z_m. $
  Expanding $z_m = sum_(i = 1)^m R_(i m) q_i$ and taking the $W$-inner product with $q_i$ for each $1 lt.eq.slant i lt.eq.slant P - 1$ yields
  $ chevron.l q_i, e_P chevron.r_W = r_(i P) + sum_(m = i)^(P - 1) R_(i m) c_m = 0 $
  by the upper-triangular system. Hence $e_P$ is $W$-orthogonal to $"span"{q_1, dots, q_(P - 1)} = "span"{z_1, dots, z_(P - 1)}$, which means $sum_(m = 1)^(P - 1) (-c_m) z_m = Pi_(P - 1) z_P$ is the exact $W$-orthogonal projection of $z_P$. In particular, if $z_P in "span"{z_1, dots, z_(P - 1)}$, then $e_P = 0$ and $Z(a) - z(a) = O(a^(P + 1))$.
]

If an earlier column $z_k$ ($k lt.eq.slant P - 1$) becomes linearly dependent (for example, in one state dimension at high order), #name("vector_pade") reduces the fit order automatically or declines the rational fit (`fit.valid == false`) and falls back to the Taylor polynomial. To keep every accepted arc strictly pole-free (even at high-multiplicity real roots where companion-matrix eigenvalues split into complex clusters), #name("pade_roots") pairs companion eigenvalues (`Float32`/`Float64`, degree above two) or generic-precision Bairstow quadratic factoring (`Double64`/`BigFloat`) with conservative recursive Bernstein-basis zero exclusion over $[0, a_"end"]$ on *both* $D(a)$ and the degree-$(P - 2)$ comparison denominator $D_(P - 2) (a)$ from the preceding Gram–Schmidt step. Each accepted arc caps $a_"end"$ strictly below $0.95$ times any real pole or unresolved Bernstein root interval and verifies the residual tolerance on sampled points along $[0, a_"end"]$ (@Elhage-Hussein2000, pp. 6989 and 6992, Eq. (10) and Section 3.3).

Consider the constructed three-state rational branch $(1 + 2 p) u_1 = p^2$, $(1 + 2 p)(1 - p) u_2 = p^3$, and $(1 + 2 p)(1 - p) u_3 = 10^(-5) p^4 (1 + 10^(-3) p^2)$ starting from zero along $p = a$. Its nearest pole is the negative real pole at $a = -1 / 2$ (setting Taylor convergence radius $rho = #number("padeRadius")$) and its first forward pole sits at $a = #number("padePole")$. In @fig-anm_pade_arc (left), the order-five Taylor residual $16 a^6$ stops at $a = #number("taylorEnd")$ (defect $2.62 times 10^(-8)$ below the $10^(-7)$ limit crossed at $a = 0.0429$), whereas simultaneous vector Padé crosses $rho = #number("padeRadius")$ cleanly and advances to $a = #number("padeEnd")$ while stopping safely before the forward pole $a = #number("padePole")$. In @fig-anm_pade_arc (right), using metric $"diag"(1, 0.2)$, tolerance $10^(-8)$, PALC step cap $0.0385$, and unpolished order-twenty ANM (`pade = false`), #name("ANM") traces both folds of $u^3 - u - p = 0$ in #number("scurveAnmArcs") arcs (#number("scurveAnmFactors") factorizations) against #number("scurvePalcSteps") steps (#number("scurvePalcFactors") factorizations) for #name("PALC"). By contrast, the 32 factorizations in @quickstart reflect the default Euclidean metric with Newton endpoint polishing enabled.

#drawing("anm_pade_arc", placement: none, width: 100%, caption: [Left: sampled residual infinity norm $norm(R)_oo = norm(F(z(a)))_oo$ along a single asymptotic arc for the three-state rational branch with denominator $(1 + 2 a)(1 - a)$ (negative real pole at $-0.5$, Taylor radius $rho = #number("padeRadius")$, forward real pole at $a = #number("padePole")$); the Taylor polynomial stops at $a = #number("taylorEnd")$, whereas simultaneous vector Padé stays below the $10^(-7)$ limit up to $a = #number("padeEnd")$ before stopping safely clear of the forward pole. Right: both folds of $u^3 - u - p = 0$ traced with metric $"diag"(1, 0.2)$ in #number("scurveAnmArcs") unpolished ANM arcs (#number("scurveAnmFactors") factorizations) versus #number("scurvePalcSteps") PALC steps (#number("scurvePalcFactors") factorizations).]) <fig-anm_pade_arc>

== Corrected Vannucci bifurcation indicator

To detect singularities along an asymptotic arc from a single factorization of $A_0 = F_u (z_0)$, @Vannucci1998, Section 2.5, pp. 1371–1372, Eqs. (26)–(32), introduces a scalar indicator $mu(a)$ defined by applying the tangent stiffness operator $A(a) = F_u (u(a), p(a))$ to a response $V(a)$ forced by a fixed probe vector $f in bb(R)^n$ and normalized by a fixed covector $g in bb(R)^n$ with $g^T V_0 != 0$:

$ A(a) V(a) = mu(a) f, quad g^T V(a) = g^T V_0, quad A_0 V_0 = f, quad mu_0 = 1. $ <eq-vannucci>

Whenever $A(a^*)$ becomes singular with a left null vector $w$ satisfying $w^T f != 0$ and a right null vector $v$ satisfying $g^T v != 0$, multiplying @eq-vannucci by $w^T$ forces $mu(a^*) = 0$. The function #name("anm_bifurcation_indicator") factors $A_0$ once, builds the exact Taylor series $mu(a) = sum_(k = 0)^P mu_k a^k$ using `probe_norm = f` by default (or any user-supplied $g$, such as $g = V_0$), and extracts candidate zeros inside $[0, a_"end"]$ from the roots of the Taylor polynomial $mu(a)$ for subsequent singularity refinement.

#theorem[
  Assume $A_0 = F_u (z_0)$ is nonsingular, $A_0 V_0 = f$, $g^T V_0 != 0$, and $mu_0 = 1$. For every order $k gt.eq.slant 1$, let $w_k = -sum_(j = 1)^k A_j V_(k - j)$ and solve $A_0 tilde(V)_k = w_k$. Then the exact Taylor coefficients of @eq-vannucci satisfy
  $ mu_k = -frac(g^T tilde(V)_k, g^T V_0), quad V_k = tilde(V)_k + mu_k V_0. $ <eq-vannucci-exact>
  In particular, for a quadratic residual $F(u, p) = L u + Q(u, u) - p f_0$ with symmetric bilinear form $Q$, the tangent operator satisfies $A_j V = 2 Q(u_j, V)$ for every $j gt.eq.slant 1$, so the right-hand side at order $k = 1$ is $-2 Q(u_1, V_0)$ and at order $k gt.eq.slant 2$ is $-2 sum_(j = 1)^k Q(u_j, V_(k - j))$.
] <thm-vannucci>

#proof[
  Match the coefficient of $a^k$ ($k gt.eq.slant 1$) on both sides of $A(a) V(a) = mu(a) f$:
  $ sum_(j = 0)^k A_j V_(k - j) = mu_k f. $
  Separating the $j = 0$ term gives $A_0 V_k = mu_k f - sum_(j = 1)^k A_j V_(k - j) = mu_k A_0 V_0 + w_k$. Because $A_0$ is nonsingular and $A_0 tilde(V)_k = w_k$, applying $A_0^(-1)$ yields $V_k = tilde(V)_k + mu_k V_0$. Next, matching the coefficient of $a^k$ ($k gt.eq.slant 1$) in the normalization $g^T V(a) = g^T V_0$ gives $g^T V_k = 0$. Substituting $V_k = tilde(V)_k + mu_k V_0$ yields
  $ 0 = g^T tilde(V)_k + mu_k (g^T V_0), $
  and dividing by $g^T V_0 != 0$ gives @eq-vannucci-exact. For the quadratic form $F(u, p) = L u + Q(u, u) - p f_0$, differentiating with respect to $u$ gives $A(a) V = L V + 2 Q(u(a), V)$, so matching powers of $a^j$ ($j gt.eq.slant 1$) yields $A_j V = 2 Q(u_j, V)$ identically, confirming both the nonvanishing $k = 1$ term $-2 Q(u_1, V_0)$ and the factor of two at every order $k gt.eq.slant 2$.
]

On the one-dimensional fold $F(u, p) = u^2 - p$ starting from $(u_0, p_0)$ with $u_0 != 0$, the normalization $g^T V(a) = g^T V_0$ holds the scalar $V(a) = V_0 = f / (2 u_0)$ constant, so @eq-vannucci becomes $2 u(a) V_0 = mu(a) (2 u_0 V_0)$ and therefore $mu(a) = u(a) / u_0 = 1 + (u_1 / u_0) a + dots$ with exact first-order slope $mu_1 = u_1 / u_0$. As documented in @corrections, Eq. (31) on p. 1372 of @Vannucci1998 retains $mu_1 f$ but omits $-2 Q(u_1, V_0)$ at order $k = 1$ and drops the factor of two in the higher-order sum, falsely forcing $mu_1 = 0$ on this fold.
