// Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)
#import "/WaterWaveDocs/manual.typ": *
#pagebreak(weak: true)
= Folds, branch points and branch switching <singularities>

Along a smooth branch $F(u, p) = 0$, a fold signals a loss of invertibility of the state Jacobian $F_u$ while the augmented Jacobian $J = [F_u, F_p]$ keeps full rank, whereas a simple branch point signals a rank drop of $J$ itself where two distinct solution curves cross. This chapter proves the minimal-bordered fold characterization, proves the nondegeneracy of the augmented branch-point system, gives a complete Lyapunov–Schmidt existence proof for the projected-Hessian null cone (showing both transverse branching for $Delta > 0$ and isolation for $Delta < 0$), and presents the three distinct switching methods implemented in #name("switch_branch").

== Simple folds: minimal-bordered and Moore–Spence refinement

At a point $z^* = (u^*, p^*)$ solving $F(u^*, p^*) = 0$ with $F$ twice continuously differentiable, let $A = F_u (z^*)$ and $J = [A, F_p (z^*)]$. A *simple quadratic fold* (turning point or limit point) satisfies three conditions (@Moore1980, p. 569; @Cliffe2000, pp. 51–52, Theorem 3.1; @Govaerts2000, Section 4.1, pp. 71–74). First, the state Jacobian has a one-dimensional kernel, $dim ker(A) = 1$, with nonzero right and left null vectors $v, w in bb(R)^n$ ($A v = 0$, $A^T w = 0$). Second, the parameter derivative lies outside the range of $A$, meaning $w^T F_p (z^*) != 0$ (so $J$ retains full rank $n$ and $p' (s^*) = 0$). Third, the quadratic curvature coefficient is nonzero, $w^T F_(u u) (z^*) [v, v] != 0$ (so $p'' (s^*) != 0$).

The direct Moore–Spence defining system (@Moore1980, p. 569, Eq. (2.1)) augments $F(u, p) = 0$ with $F_u (u, p) v = 0$ and $ell^T v - 1 = 0$ in $2 n + 1$ unknowns (`method = :moore_spence`, where $ell in bb(R)^n$ is a fixed normalizing vector with $ell^T v != 0$). A far smaller alternative (`method = :minimal_bordered`, the default in #name("locate_fold")) keeps the unknown count at $n + 1$ by defining a scalar test function $g(u, p)$ via a single bordered linear solve (@Govaerts2000, Section 4.1.2, pp. 73–74, Proposition 4.1.2, Eqs. (4.12)–(4.17)).

#theorem[
  Let $F$ be $C^2$ near a point $z^*$ solving $F(z^*) = 0$ with $dim ker(F_u (z^*)) = 1$ and nonzero right and left null vectors $v, w in bb(R)^n$. Choose fixed bordering vectors $p_b, q_b in bb(R)^n$ such that $w^T p_b != 0$ and $q_b^T v != 0$. For any $(u, p)$ near $z^*$, define $(v(u, p), g(u, p)) in bb(R)^n times bb(R)$ as the unique solution of the nonsingular bordered system
  $ mat(F_u (u, p), p_b; q_b^T, 0) mat(v; g) = mat(0; 1). $ <eq-min-fold>
  Then:
  + Near $z^*$, the scalar function $g(u, p)$ vanishes if and only if $F_u (u, p)$ is singular; in particular, $g(z^*) = 0$ and $v(z^*)$ spans $ker(F_u (z^*))$.
  + Writing $(w(u, p), tilde(g)(u, p))$ for the transpose bordered solution of $mat(F_u^T, q_b; p_b^T, 0) (w; tilde(g)) = (0; 1)$, the derivatives of $g$ satisfy
    $ g_u (u, p) = -w(u, p)^T F_(u u) (u, p) [v(u, p), dot], quad g_p (u, p) = -w(u, p)^T F_(u p) (u, p) v(u, p). $ <eq-min-fold-grad>
  + The $(n + 1) times (n + 1)$ minimally extended system $F(u, p) = 0$, $g(u, p) = 0$ has a nonsingular Jacobian at $z^*$ if and only if $z^*$ is a simple quadratic fold (that is, both $w^T F_p (z^*) != 0$ and $w^T F_(u u) (z^*) [v, v] != 0$).
] <thm-fold>

#proof[
  By @thm-abcd (Case 2), the conditions $w^T p_b != 0$ and $q_b^T v != 0$ ensure that the bordered matrix $M(z) = mat(F_u (z), p_b; q_b^T, 0)$ is nonsingular at $z^*$ and hence on an open neighbourhood of $z^*$ by continuity.

  *Step 1 (characterizing zeros of $g$).* On this neighbourhood, $M(z) (v; g) = (0; 1)$ is equivalent to $F_u (z) v + g p_b = 0$ and $q_b^T v = 1$. If $g(z) = 0$, then $F_u (z) v = 0$ with $v != 0$ (since $q_b^T v = 1$), so $F_u (z)$ is singular. Conversely, if $F_u (z)$ is singular with left null vector $w_z$, multiplying $F_u (z) v + g p_b = 0$ on the left by $w_z^T$ gives $g (w_z^T p_b) = 0$; since $w_z^T p_b != 0$ near $z^*$, we obtain $g(z) = 0$.

  *Step 2 (exact gradient of $g$).* Differentiating $M(z) (v(z); g(z)) = (0; 1)$ in any direction $delta z = (delta u, delta p)$ yields
  $ mat(F_u, p_b; q_b^T, 0) mat(delta v; delta g) = mat(-delta F_u dot v; 0), $
  where $delta F_u = F_(u u) [dot, delta u] + F_(u p) delta p$. Multiplying on the left by the transpose solution $(w^T, tilde(g))$, which satisfies $w^T F_u + tilde(g) q_b^T = 0$ and $w^T p_b = 1$, gives
  $ (w^T F_u + tilde(g) q_b^T) delta v + (w^T p_b) delta g = -w^T (delta F_u dot v). $
  The coefficient of $delta v$ vanishes identically and $w^T p_b = 1$, leaving $delta g = -w^T (delta F_u dot v)$, which proves @eq-min-fold-grad.

  *Step 3 (nonsingularity of the extended Jacobian).* At $z^*$, the Jacobian of $(F, g)$ is the singly bordered matrix
  $ J_"fold" = mat(F_u (z^*), F_p (z^*); g_u (z^*), g_p (z^*)). $
  By @thm-abcd (Case 2) applied to $J_"fold"$, because $dim ker(F_u (z^*)) = 1$ with right and left null vectors $v(z^*)$ and $w(z^*)$, the matrix $J_"fold"$ is nonsingular if and only if $w(z^*)^T F_p (z^*) != 0$ and $g_u (z^*) v(z^*) != 0$. Substituting @eq-min-fold-grad yields $g_u (z^*) v(z^*) = -w(z^*)^T F_(u u) (z^*) [v(z^*), v(z^*)]$. Thus $J_"fold"$ is nonsingular if and only if both fold nondegeneracy conditions hold.
]

== Simple branch points and projected-Hessian branch switching

At a simple branch point $z^* = (u^*, p^*)$, the full augmented Jacobian $J(z^*) = [F_u (z^*), F_p (z^*)] in bb(R)^(n times (n + 1))$ drops rank from $n$ to $n - 1$. Consequently, $dim ker(J(z^*)) = 2$ and $dim ker(J(z^*)^T) = 1$, spanned by a unit left null vector $w^* in bb(R)^n$ satisfying $J(z^*)^T w^* = 0$. Because $F(z) = 0$ is singular at $z^*$, #name("locate_branch_point") solves the nonsingular augmented system of @Govaerts2000, Section 7.8.4, p. 249, Eq. (7.132):

$ F(u, p) + gamma w = 0, quad J(u, p)^T w = 0, quad w^T w - 1 = 0, $ <eq-govaerts-bp>

in the $2 n + 2$ unknowns $(u, p, w, gamma) in bb(R)^n times bb(R) times bb(R)^n times bb(R)$, where $gamma$ is a scalar unfolding variable that vanishes identically at every true branch point of $F(u, p) = 0$.

#theorem[
  Let $F$ be $C^3$ near $z^* = (u^*, p^*)$ with $F(z^*) = 0$, $"rank"(J(z^*)) = n - 1$, unit left null vector $w^* in ker(J(z^*)^T)$, and orthonormal basis $Phi = [phi_1, phi_2] in bb(R)^((n + 1) times 2)$ of $ker(J(z^*))$. Define the $2 times 2$ symmetric projected Hessian matrix $H in bb(R)^(2 times 2)$ by
  $ H_(i j) = (w^*)^T D^2 F(z^*) [phi_i, phi_j] quad (i, j in {1, 2}), $ <eq-proj-hessian>
  and let $Delta = -det(H) = H_(1 2)^2 - H_(1 1) H_(2 2)$ be its discriminant.
  + The augmented system @eq-govaerts-bp has a solution $(z^*, w^*, 0)$, and its $(2 n + 2) times (2 n + 2)$ Jacobian at $(z^*, w^*, 0)$ is nonsingular if and only if $det(H) != 0$.
  + Every smooth solution curve $z(s)$ of $F(z) = 0$ passing through $z^*$ with nonzero tangent $t = alpha_1 phi_1 + alpha_2 phi_2 in ker(J(z^*))$ satisfies the algebraic bifurcation equation
    $ (alpha_1, alpha_2) H mat(alpha_1; alpha_2) = H_(1 1) alpha_1^2 + 2 H_(1 2) alpha_1 alpha_2 + H_(2 2) alpha_2^2 = 0. $ <eq-abe>
  + In a sufficiently small neighbourhood of $z^*$, if $Delta > 0$ then the solution set of $F(z) = 0$ consists of *exactly two* smooth curves crossing transversely at $z^*$ along the two real null lines of @eq-abe; if $Delta < 0$ then $z^*$ is an isolated solution of $F(z) = 0$. (This holds for any corank-one augmented Jacobian, including when $"rank"(F_u (z^*)) = n - 2$.)
] <thm-branch-cone>

#proof[
  Let $J^* = J(z^*)$. Because $"rank"(J^*) = n - 1$, we have the orthogonal decompositions $bb(R)^n = "range"(J^*) plus.o "span"{w^*}$ and $bb(R)^(n + 1) = "range"((J^*)^T) plus.o "span"{phi_1, phi_2}$.

  *Step 1 (nonsingularity of @eq-govaerts-bp).* Linearizing @eq-govaerts-bp around $(z^*, w^*, 0)$ in increments $(delta z, delta w, delta gamma)$ gives the homogeneous system
  $ J^* delta z + w^* delta gamma = 0, quad (D^2 F(z^*)[delta z, dot])^T w^* + (J^*)^T delta w = 0, quad (w^*)^T delta w = 0. $
  Multiplying the first equation on the left by $(w^*)^T$ gives $(w^*)^T J^* delta z + ((w^*)^T w^*) delta gamma = delta gamma = 0$, because $(J^*)^T w^* = 0$ and $(w^*)^T w^* = 1$. Substituting $delta gamma = 0$ reduces the first equation to $J^* delta z = 0$, so $delta z = alpha_1 phi_1 + alpha_2 phi_2 = Phi alpha$ for some $alpha in bb(R)^2$. Multiplying the second equation on the left by $Phi^T$ eliminates $(J^*)^T delta w$ (since $Phi^T (J^*)^T = (J^* Phi)^T = 0$) and produces
  $ Phi^T (D^2 F(z^*)[Phi alpha, dot])^T w^* = H alpha = 0. $
  If $det(H) != 0$, then $alpha = 0$, so $delta z = 0$. The second equation then collapses to $(J^*)^T delta w = 0$, which implies $delta w = beta w^*$, and the third equation $(w^*)^T delta w = beta = 0$ yields $delta w = 0$. Conversely, if $det(H) = 0$, choose $alpha != 0$ with $H alpha = 0$ and set $delta z = Phi alpha != 0$. Then $(D^2 F(z^*)[delta z, dot])^T w^*$ is orthogonal to $ker(J^*)$, so it lies in $"range"((J^*)^T)$; hence there exists a unique $delta w in "range"(J^*)$ solving $(J^*)^T delta w = -(D^2 F(z^*)[delta z, dot])^T w^*$ with $(w^*)^T delta w = 0$, giving a nonzero null vector $(delta z, delta w, 0)$. This proves part 1.

  *Step 2 (deriving @eq-abe).* Let $z(s)$ be a twice continuously differentiable curve with $F(z(s)) = 0$, $z(0) = z^*$, and $t = z'(0) != 0$. Differentiating $F(z(s)) = 0$ once at $s = 0$ gives $J^* t = 0$, so $t = alpha_1 phi_1 + alpha_2 phi_2$. Differentiating a second time at $s = 0$ yields $D^2 F(z^*)[t, t] + J^* z''(0) = 0$. Multiplying on the left by $(w^*)^T$ annihilates $(w^*)^T J^* z''(0) = ((J^*)^T w^*)^T z''(0) = 0$ and leaves $(w^*)^T D^2 F(z^*)[Phi alpha, Phi alpha] = alpha^T H alpha = 0$, which is @eq-abe.

  *Step 3 (Lyapunov–Schmidt reduction and Morse normal form for part 3).* Write every point near $z^*$ uniquely as $z = z^* + Phi alpha + y$ with $alpha in bb(R)^2$ and $y in Y = "range"((J^*)^T) = ker(J^*)^perp$. Let $P_R = I - w^* (w^*)^T$ be the orthogonal projection onto $"range"(J^*)$. The equation $F(z) = 0$ is equivalent to the pair $P_R F(z^* + Phi alpha + y) = 0$ and $(w^*)^T F(z^* + Phi alpha + y) = 0$. Because the restriction of $J^*$ from $Y$ onto $"range"(J^*)$ is a linear isomorphism, the implicit function theorem yields a unique $C^3$ map $alpha mapsto y(alpha) in Y$ near $alpha = 0$ solving $P_R F(z^* + Phi alpha + y(alpha)) = 0$ with $y(0) = 0$. Differentiating $P_R F(z^* + Phi alpha + y(alpha)) = 0$ at $alpha = 0$ gives $J^* (Phi + D y(0)) = J^* D y(0) = 0$, and because $D y(0)$ takes values in $Y$ where $J^*$ is injective, $D y(0) = 0$.

  Substituting $y(alpha)$ into the remaining scalar equation defines the $C^3$ bifurcation function $f(alpha) = (w^*)^T F(z^* + Phi alpha + y(alpha))$, which satisfies $f(0) = 0$, $nabla f(0) = (w^*)^T J^* (Phi + D y(0)) = 0$, and $D^2 f(0) = H$ (using $D y(0) = 0$ and $(w^*)^T J^* D^2 y(0) = 0$). By Taylor's theorem with integral remainder,
  $ f(alpha) = alpha^T B(alpha) alpha, quad B(alpha) = integral_0^1 (1 - tau) D^2 f(tau alpha) d tau, quad B(0) = frac(1, 2) H, $
  where $B(alpha)$ is $C^1$ and symmetric. Because $det(H) != 0$, rotating $alpha$ by an orthogonal matrix $Q$ that diagonalizes $H$ makes $B_(1 1) (0) = lambda_1 / 2 != 0$ and $B_(2 2) (0) = lambda_2 / 2 != 0$, where $lambda_1, lambda_2$ are the eigenvalues of $H$ satisfying $lambda_1 lambda_2 = det(H) = -Delta$. Completing the square near $alpha = 0$ gives
  $ f(alpha) = "sgn"(lambda_1) zeta_1 (alpha)^2 + "sgn"(lambda_2) zeta_2 (alpha)^2, $
  where $zeta_1 (alpha) = sqrt(|B_(1 1) (alpha)|) (alpha_1 + (B_(1 2) (alpha) / B_(1 1) (alpha)) alpha_2)$ and $zeta_2 (alpha) = sqrt(|B_(2 2) (alpha) - B_(1 2) (alpha)^2 / B_(1 1) (alpha)|) alpha_2$. Both square-root arguments stay strictly positive near $alpha = 0$ because $B(0) = "diag"(lambda_1 / 2, lambda_2 / 2)$, and the Jacobian of $alpha mapsto (zeta_1, zeta_2)$ at $alpha = 0$ is $"diag"(sqrt(|lambda_1| / 2), sqrt(|lambda_2| / 2))$, which is invertible. By the inverse function theorem, $(zeta_1, zeta_2)$ is a local $C^1$ diffeomorphism near $alpha = 0$. When $Delta > 0$, $lambda_1$ and $lambda_2$ have opposite signs, so $f(alpha) = 0$ is equivalent locally to $zeta_1^2 - zeta_2^2 = (zeta_1 - zeta_2)(zeta_1 + zeta_2) = 0$, which is the union of exactly two smooth curves crossing transversely at $z^*$ along the two real null lines of @eq-abe. When $Delta < 0$, $lambda_1$ and $lambda_2$ share the same sign, so $f(alpha) = 0$ implies $zeta_1 = zeta_2 = 0$ and hence $alpha = 0$, proving that $z^*$ is locally isolated.
]

Special cases of @thm-branch-cone with a known trivial branch or state rank $n - 1$ appear in @Crandall1971, p. 325, Theorem 1.7, and @Keller1986, pp. 85–86, Eq. (5.12). Given a refined branch point `bp`, #name("branch_directions") computes $H$, evaluates its eigenvalues through an equilibrated generic-precision $2 times 2$ symmetric eigensolver (recovering the smaller eigenvalue from $det(H) / lambda_"big"$ so extreme scaling such as $10^(10) u^2 - 10^(-10) p^2$ suffers zero cancellation), tests $Delta$ relative to the Hessian magnitude, and returns both normalized directions $t^((1))$ and $t^((2))$ alongside the incoming-branch match. When $Delta lt.eq.slant 0$ (as at the isolated zero $u^2 + p^2 = 0$, where $H = "diag"(2, 2)$ and $Delta = -4$), or when the candidate fails to solve $F(z^*) = 0$ or has nonzero unfolding $|gamma|$ (as at a disjoint near-miss $u(u - p) - delta = 0$ with $delta > 0$), `bp.diagnostics.is_simple_bp` is marked `false` and #name("switch_branch") refuses to launch a spurious branch. When verified, #name("switch_branch") implements three genuinely distinct methods (@Keller1986, pp. 94–96, including Method IV on p. 96; @Allgower2003, Section 8.3): `:algebraic` predicts along $z^* plus.minus h t_"sec"$ and corrects in the hyperplane orthogonal to $t_"sec"$; `:transverse` predicts along $z^* plus.minus h q$ ($q perp t_"in"$ in $ker J^*$) and corrects on $q^T W (z - z^*) = plus.minus h$; and `:desingularized` solves the divided-difference system $(F(z^* + h t) - F(z^*)) / h = 0$ on the unit sphere $norm(t)_W^2 = 1$ to place the switched point at exact distance $h$.

#pagebreak(weak: true)
= Operator deflation for disconnected branches <deflation>

Even with fold continuation and branch switching, any branch that never touches the primary family (an isola, a multi-crest solitary wave, or an asymmetric state disconnected in the chosen parameter slice) remains invisible to local continuation. Operator deflation (@Farrell2015, Section 3; @Farrell2016, p. 4, Algorithm 2.1; @Trefethen2017a, pp. 202 and 208) modifies the residual at a fixed parameter $p$ so that Newton's method is repelled from every previously found root $u_1, dots, u_N$ without altering any undiscovered root.

== Shifted deflation and exact rank-one Newton step

Fix $p in bb(R)$ and write $F(u) = F(u, p)$ with state Jacobian $J(u) = F_u (u, p)$. Given previously discovered distinct simple roots $u_1, dots, u_N in bb(R)^n$, a positive-definite weight matrix $Q$, a deflation power $r gt.eq.slant 1$ (chosen at least as large as the multiplicity of any higher-order zero to prevent $m(u) F(u)$ from tending to zero there), and a nonnegative shift $sigma gt.eq.slant 0$, #name("DeflationOperator") defines the scalar multiplier (#name("deflation_factor")) and deflated residual (#name("deflated_residual")):

$ m_i (u) = norm(u - u_i)_Q^(-r) + sigma, quad m(u) = product_(i = 1)^N m_i (u), quad G(u) = m(u) F(u). $ <eq-deflation>

Adding $sigma > 0$ keeps $m(u) gt.eq.slant sigma^N > 0$ bounded away from zero at large $norm(u)_Q$, preventing Newton iterates from drifting to artificial zeros at infinity. Remarkable algebraic structure makes every deflated Newton step cost the exact same linear solve as a single undeflated Newton step.

#theorem[
  Let $u in bb(R)^n$ satisfy $u != u_i$ for all $i = 1, dots, N$, and assume $J(u) = F_u (u)$ is nonsingular. Let $delta u = -J(u)^(-1) F(u)$ denote the ordinary undeflated Newton step, and define the logarithmic gradient of $m(u)$ by
  $ w(u) = nabla log m(u) = -r sum_(i = 1)^N frac(norm(u - u_i)_Q^(-r - 2), norm(u - u_i)_Q^(-r) + sigma) Q (u - u_i). $ <eq-deflation-grad>
  Then:
  + For any number $N$ of deflated roots, the Jacobian of $G(u) = m(u) F(u)$ is a rank-one update of $m(u) J(u)$:
    $ G_u (u) = m(u) (J(u) + F(u) w(u)^T). $
  + Whenever $1 - w(u)^T delta u != 0$, the deflated Newton step $delta u_d = -G_u (u)^(-1) G(u)$ is a scalar multiple of the undeflated Newton step $delta u$:
    $ delta u_d = frac(1, 1 - w(u)^T delta u) delta u. $ <eq-deflation-sm>
] <thm-deflation>

#proof[
  We differentiate $m(u)$ explicitly and apply the Sherman–Morrison formula (@Keller1986, p. 35, Lemma 2.29; @Farrell2015, Section 3).

  *Step 1 (gradient of $log m$).* Let $rho_i (u) = norm(u - u_i)_Q = ((u - u_i)^T Q (u - u_i))^(1 / 2)$. For $u != u_i$, differentiating $rho_i^2$ gives $2 rho_i nabla rho_i = 2 Q (u - u_i)$, so $nabla rho_i = rho_i^(-1) Q (u - u_i)$. Applying the chain rule to $m_i (u) = rho_i (u)^(-r) + sigma$ yields
  $ nabla m_i (u) = -r rho_i^(-r - 1) nabla rho_i = -r rho_i^(-r - 2) Q (u - u_i). $
  Because $log m(u) = sum_(i = 1)^N log m_i (u)$ and $m_i (u) > 0$, differentiating term by term produces $w(u) = nabla log m(u) = sum_(i = 1)^N (nabla m_i (u)) / m_i (u)$, which is @eq-deflation-grad.

  *Step 2 (product rule for $G_u$).* Because $nabla m(u) = m(u) w(u)$, differentiating $G(u) = m(u) F(u)$ gives
  $ G_u (u) = m(u) J(u) + F(u) (nabla m(u))^T = m(u) (J(u) + F(u) w(u)^T). $

  *Step 3 (Sherman–Morrison inversion).* Because $m(u) > 0$, the deflated Newton equation $G_u (u) delta u_d = -G(u)$ cancels $m(u)$ and simplifies to
  $ (J(u) + F(u) w(u)^T) delta u_d = -F(u). $
  Premultiplying both sides by $J(u)^(-1)$ and substituting $J(u)^(-1) F(u) = -delta u$ yields
  $ (I - delta u w(u)^T) delta u_d = delta u. $
  Rearranging gives $delta u_d = delta u + (w(u)^T delta u_d) delta u = (1 + w(u)^T delta u_d) delta u$, showing that $delta u_d = tau delta u$ is parallel to $delta u$. Substituting $delta u_d = tau delta u$ into $(I - delta u w(u)^T) (tau delta u) = delta u$ gives $tau (1 - w(u)^T delta u) delta u = delta u$. When $delta u = 0$, both sides vanish with $delta u_d = 0$; when $delta u != 0$ and $1 - w(u)^T delta u != 0$, dividing by $1 - w(u)^T delta u$ yields $tau = 1 / (1 - w(u)^T delta u)$ and therefore @eq-deflation-sm.
]

In #name("deflated_newton"), `log m` and $w(u)$ are evaluated in scaled log-space (treating $sigma = 0$ separately to prevent overflow or $0 times oo$ at huge distances), and whenever the base factorization fails or $|1 - w^T delta u|$ cancels, the solver falls back cleanly to a direct factorization of $J(u) + F(u) w(u)^T$. Every returned state refreshes both the *undeflated* residual $norm(F(u))_oo$ and the minimum separation from known roots before reporting convergence. Stepping across a discrete parameter grid $p_0, p_1, dots, p_M$ with #name("deflated_continuation") executes the two-pass procedure of @Farrell2016, p. 4, Algorithm 2.1, retaining both previously continued roots and original user seeds across slices. Passing discrete symmetry maps (`symmetry_maps`) applies each supplied map once per discovered root to deflate symmetric images automatically (for cyclic groups of order three or higher, supply all group powers when full orbit closure is desired). Once deflation discovers a point on an isola, #name("PALC") or #name("ANM") traces the complete closed loop, as shown alongside pitchfork branch switching in @fig-branching_isola.

#drawing("branching_isola", placement: none, width: 100%, caption: [Left: locating the supercritical pitchfork branch point of $u (u^2 - p) = 0$ via @eq-govaerts-bp and switching onto both symmetric secondary arms via @thm-branch-cone. Right: discovering the disconnected isola $(u - 2)^2 + (p - 1)^2 = 1/4$ alongside the primary branch $u = 0.1 p$ with deflated continuation (three distinct roots exist for $#number("isolaLeftParam") < p < #number("isolaPeakParam")$, with two at the fold endpoints) and tracing the closed isola with pseudo-arclength continuation.]) <fig-branching_isola>
