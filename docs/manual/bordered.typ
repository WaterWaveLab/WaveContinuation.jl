// Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)
#import "/WaterWaveDocs/manual.typ": *
#pagebreak(weak: true)
= Bordered linear systems <bordered>

Every tangent computation, pseudo-arclength Newton correction, asymptotic power-series recurrence, and singularity refinement solves a bordered linear system of the form

$ M mat(x; y) = mat(A, B; C^T, D) mat(x; y) = mat(f; g), $ <eq-bordered>

where $A in bb(R)^(n times n)$ is the state Jacobian (or a preconditioned core operator), $B in bb(R)^(n times m)$ holds parameter or unfolding columns, $C^T in bb(R)^(m times n)$ holds orthogonality or phase constraints, and $D in bb(R)^(m times m)$ couples the border unknowns. Near a fold or a symmetry-reduced bifurcation, the core block $A$ becomes arbitrarily ill-conditioned or strictly singular, even while the full bordered matrix $M$ remains well-conditioned. This chapter proves the exact nonsingularity criterion for $M$, establishes why naive block elimination fails in finite precision, proves why mixed block elimination succeeds, and extends the framework to wider borders and preconditioned Krylov solvers.

== Keller's ABCD lemma

Before choosing an elimination strategy, one must know exactly when the bordered matrix $M$ in @eq-bordered is nonsingular despite a rank drop in $A$. The classical characterization is due to @Keller1986, p. 67, Lemma 4.9, Eqs. (4.9)–(4.10), and is presented in @Cliffe2000, p. 51, Lemma 3.1, and @Govaerts2000, Section 3.2, pp. 50–51, Proposition 3.2.1.

#theorem[
  Let $M = mat(A, b; c^T, d)$ be a singly bordered matrix ($m = 1$) with $A in bb(R)^(n times n)$, $b, c in bb(R)^n$, and $d in bb(R)$.
  + If $A$ is nonsingular, then $M$ is nonsingular if and only if the Schur complement $sigma_s = d - c^T A^(-1) b$ is nonzero.
  + If $dim ker(A) = 1$, with nonzero right and left null vectors $v, w in bb(R)^n$ satisfying $A v = 0$ and $A^T w = 0$, then $M$ is nonsingular if and only if both $w^T b != 0$ and $c^T v != 0$.
  + If $dim ker(A) gt.eq.slant 2$, then $M$ is singular for every choice of $b$, $c$, and $d$.
] <thm-abcd>

#proof[
  We establish the three cases in order by characterizing the null space of $M$.

  *Case 1 (nonsingular core).* Suppose $A$ is invertible and $M (x; y) = 0$. The first block row gives $A x + b y = 0$, hence $x = -A^(-1) b y$. Substituting this relation into the second row yields $(d - c^T A^(-1) b) y = 0$. If $sigma_s = d - c^T A^(-1) b != 0$, then $y = 0$ and consequently $x = 0$, so $ker(M) = {0}$. Conversely, if $sigma_s = 0$, then the nonzero vector $(-A^(-1) b; 1)$ lies in $ker(M)$, so $M$ is singular.

  *Case 2 (rank $n - 1$ core).* Suppose $ker(A) = "span"{v}$ and $ker(A^T) = "span"{w}$ with $v != 0$ and $w != 0$. By the fundamental theorem of linear algebra, a linear equation $A x = r$ admits a solution if and only if $w^T r = 0$. Assume first that $w^T b != 0$ and $c^T v != 0$, and let $M (x; y) = 0$. Multiplying the first block row $A x + b y = 0$ on the left by $w^T$ yields $w^T A x + (w^T b) y = (w^T b) y = 0$. Because $w^T b != 0$, we obtain $y = 0$, which reduces the first row to $A x = 0$. Hence $x = alpha v$ for some scalar $alpha in bb(R)$. Substituting $x = alpha v$ and $y = 0$ into the second row $c^T x + d y = 0$ gives $alpha (c^T v) = 0$. Because $c^T v != 0$, we conclude $alpha = 0$ and therefore $x = 0$. Thus $M$ is nonsingular.

  Conversely, suppose $M$ is nonsingular. If $c^T v = 0$, then the nonzero vector $(v; 0)$ satisfies $A v + b dot 0 = 0$ and $c^T v + d dot 0 = 0$, contradicting nonsingularity. If $w^T b = 0$, then $b in "range"(A)$ by the Fredholm alternative, so there exists $x_b in bb(R)^n$ such that $A x_b = -b$. Because $c^T v != 0$, setting $alpha = -(d + c^T x_b) / (c^T v)$ defines $x = x_b + alpha v$ satisfying $A x + b = A x_b + b = 0$ and $c^T x + d = c^T x_b + alpha (c^T v) + d = 0$. The nonzero vector $(x; 1)$ therefore lies in $ker(M)$, again contradicting nonsingularity. Hence both $w^T b != 0$ and $c^T v != 0$ are necessary.

  *Case 3 (rank at most $n - 2$).* Suppose $dim ker(A) gt.eq.slant 2$, and choose two linearly independent vectors $v_1, v_2 in ker(A)$. The linear functional $v mapsto c^T v$ maps the two-dimensional subspace $"span"{v_1, v_2}$ into $bb(R)$, so its kernel within $"span"{v_1, v_2}$ has dimension at least one by the rank–nullity theorem. Selecting a nonzero vector $v_0 in ker(A)$ with $c^T v_0 = 0$ yields $M (v_0; 0) = (A v_0; c^T v_0) = (0; 0)$, proving that $M$ is singular.
]

For a wider border of width $m gt.eq.slant 2$ with $k = dim ker(A) lt.eq.slant m$, let the columns of $V in bb(R)^(n times k)$ and $W in bb(R)^(n times k)$ form bases of $ker(A)$ and $ker(A^T)$, and let $A^+$ denote the Moore–Penrose pseudoinverse of $A$. Decomposing $x = -A^+ B y + V alpha$ reduces $M (x; y) = 0$ to the $(m + k) times (m + k)$ system
$ mat(D - C^T A^+ B, C^T V; W^T B, 0) mat(y; alpha) = 0, $
where the bottom block row is the solvability condition $W^T B y = 0$. Thus $M$ is nonsingular if and only if this $(m + k) times (m + k)$ matrix is nonsingular. When $k = m$, that criterion simplifies to $W^T B in bb(R)^(k times m)$ having full row rank $k$ and $C^T V in bb(R)^(m times k)$ having full column rank $k$; when $k < m$, both rank conditions are necessary but not sufficient without invertibility of the reduced block $D - C^T A^+ B$ on $ker(W^T B)$ (for instance, $A = [0]$, $B = C = [1, 0]$, $D = 0_2$ has $k = 1 < m = 2$ and rank-one overlaps yet a zero bottom row).

== Block elimination, mixed elimination, and single-precision breakdown

When $A$ carries exploitable sparsity or band structure, forming and factoring the full $(n + m) times (n + m)$ matrix $M$ with #name("DirectBordered") can destroy fill-in patterns or be unavailable in a black-box solver for $A$. Block elimination reuses a single factorization of $A$ to solve @eq-bordered whenever $A$ is nonsingular and the Schur complement $sigma_s = d - c^T A^(-1) b$ is nonzero. Following @Govaerts1991, Proposition 3.1, and @Govaerts2000, Section 3.6.2, pp. 63–65, three single-border elimination schemes ($m = 1$) solve $A x + b y = f$ and $c^T x + d y = g$.

*Doolittle block elimination* (#name("BEDBordered"), @Govaerts2000, p. 63, Eq. (3.45)): solve $A^T w = c$, set $delta^* = d - w^T b$, compute $y = (g - w^T f) / delta^*$, and solve $A x = f - b y$.

*Crout block elimination* (#name("BECBordered"), @Govaerts2000, p. 63, Eq. (3.46)): solve $A v = b$, set $delta = d - c^T v$, solve $A xi = f$, set $y = (g - c^T xi) / delta$, and form $x = xi - v y$.

*Mixed block elimination* (#name("BEMBordered"), @Govaerts1991; @Govaerts2000, p. 65): precompute both $A^T w = c$ with $delta^* = d - w^T b$ and $A v = b$ with $delta = d - c^T v$; compute the Doolittle estimate $y_1 = (g - w^T f) / delta^*$, form the shifted right-hand sides $f_1 = f - b y_1$ and $g_1 = g - d y_1$, solve $A xi = f_1$, compute the Crout correction $y_2 = (g_1 - c^T xi) / delta$, and return $x = xi - v y_2$ and $y = y_1 + y_2$.

In exact arithmetic all three schemes agree whenever $A$ and $M$ are nonsingular. In floating-point arithmetic, however, BED and BEC suffer severe loss of accuracy as $A$ approaches singularity, whereas BEM satisfies the conditional backward-error bound of @Govaerts1991, Theorem 3.5, p. 477, Eqs. (23)–(25), and Discussion 3.6, p. 479, which suppresses linear $u_m / epsilon$ amplification down to an $O(u_m^2 norm((A + Delta A)^(-1)) norm(M))$ second-order threshold (here $u_m$ denotes unit roundoff). The library measures accuracy via the infinity-norm Rigal–Gaches relative backward error (@Higham2002, p. 120, Theorem 7.1, Eqs. (7.1)–(7.2)):

$ rho_"RG" (hat(x), hat(y)) = frac(norm(mat(f; g) - M mat(hat(x); hat(y)))_oo, norm(M)_oo norm(mat(hat(x); hat(y)))_oo + norm(mat(f; g))_oo), $ <eq-rg>

taking $rho_"RG" = 0$ for an exact zero residual with zero data and scaling positive summands in #name("rigal_gaches_error") to prevent denominator overflow. The next theorem proves on the canonical $2 times 2$ specialization of @Govaerts2000, pp. 63–66, why both BED and BEC lose every digit of the state component at an exact power-of-two pivot below half unit roundoff while BEM recovers the exact state.

#theorem[
  Consider the $2 times 2$ bordered system @eq-bordered with $A = [epsilon]$, $b = [1]$, $c = [1]$, $d = 0$, $f = ["fl"(1 - epsilon)]$, and $g = -1$ in IEEE binary floating-point arithmetic with unit roundoff $u_m$ ($u_m = 2^(-24) approx 5.96 times 10^(-8)$ in `Float32`), using exact or widened inner products and rounding each computed unknown $(y_1, xi, y_2, hat(x), hat(y))$ to working precision. Suppose $epsilon = 2^(-k)$ is an exact normal power of two satisfying $0 < epsilon < u_m / 2$ (for example $epsilon = 2^(-26)$ in `Float32`) with exact representable reciprocal $1 / epsilon = 2^k$. Then $"fl"(1 - epsilon) = 1$, $"fl"(1 + epsilon) = 1$, and the stored rounded system $epsilon x + y = 1$, $x = -1$ has exact solution $x = -1$, $y = 1 + epsilon$.
  + Both Doolittle block elimination (BED) and Crout block elimination (BEC) return $hat(x) = 0$ and $hat(y) = 1$, suffering unit state error $|hat(x) - x| = 1$ and Rigal–Gaches backward error $rho_"RG" = 1 / (2 + epsilon) approx 1 / 2$.
  + Mixed block elimination (BEM) returns $hat(x) = -1$ (zero state error) and $hat(y) = 1$, with Rigal–Gaches backward error $rho_"RG" = epsilon / (2 + epsilon) < u_m / 4$.
] <thm-f32-bem>

#proof[
  Because $0 < epsilon < u_m / 2$, rounding $1 - epsilon$ to working precision gives $f = 1$, so the matrix and right-hand side stored in working precision are $M = mat(epsilon, 1; 1, 0)$ and $(f; g) = (1; -1)$. Direct substitution confirms $epsilon (-1) + (1 + epsilon) = 1$ and $-1 = -1$. Note that $norm(M)_oo = max(epsilon + 1, 1) = 1 + epsilon$ and $norm((f; g))_oo = 1$. Because $epsilon = 2^(-k)$ is a normal power of two with representable reciprocal, $1 / epsilon = 2^k$ is exact in working precision with zero rounding error.

  *Step 1 (BED breakdown).* Solving $A^T w = c$ gives $w = 2^k$ and $delta^* = 0 - w b = -2^k$ exactly. Evaluating $y = (g - w f) / delta^* = (-1 - 2^k) / (-2^k) = 1 + epsilon$ in widened precision and rounding to working precision gives $hat(y) = "fl"(1 + epsilon) = 1$ because $epsilon < u_m / 2$. Forming the right-hand side for $x$ yields $f - b hat(y) = 1 - 1 = 0$, so solving $A hat(x) = 0$ gives $hat(x) = 0$. The residual is $r = (1 - (0 + 1); -1 - 0) = (0; -1)$, so $norm(r)_oo = 1$, $norm((hat(x); hat(y)))_oo = 1$, and @eq-rg gives $rho_"RG" (0, 1) = 1 / ((1 + epsilon) dot 1 + 1) = 1 / (2 + epsilon)$.

  *Step 2 (BEC breakdown).* Solving $A v = b$ and $A xi = f$ yields $v = 2^k$, $delta = -2^k$, and $xi = 2^k$ exactly. Again, $y = (g - c xi) / delta = 1 + epsilon$ rounds to $hat(y) = "fl"(1 + epsilon) = 1$. Subtracting $v hat(y)$ from $xi$ cancels identically:
  $ hat(x) = xi - v hat(y) = 2^k - 2^k dot 1 = 0. $
  The residual is again $(0; -1)$, giving $|hat(x) - x| = 1$ and $rho_"RG" (0, 1) = 1 / (2 + epsilon)$.

  *Step 3 (BEM stability).* The first half-step computes $y_1 = "fl"(1 + epsilon) = 1$ and forms the shifted right-hand sides $f_1 = f - b y_1 = 1 - 1 = 0$ and $g_1 = g - d y_1 = -1$ *before* solving with $A$. Solving $A xi = f_1 = 0$ yields $xi = 0$ with zero $1 / epsilon$ amplification. Because $v = 2^k$ and $delta = -2^k$ are exact powers of two, the second half-step computes $y_2 = "fl"((g_1 - c xi) / delta) = "fl"((-1) / (-2^k)) = 2^(-k) = epsilon$ exactly, and updating yields
  $ hat(x) = xi - v y_2 = 0 - 2^k dot 2^(-k) = -1, quad hat(y) = "fl"(y_1 + y_2) = "fl"(1 + epsilon) = 1. $
  Thus $|hat(x) - x| = 0$ identically, the residual is $(epsilon; 0)$, and @eq-rg gives $rho_"RG" (-1, 1) = epsilon / (2 + epsilon) < u_m / 4$. (For a general non-power-of-two pivot $epsilon < u_m / 2$, rounding in $v = "fl"(1 / epsilon)$ and $y_2 = "fl"(1 / v)$ introduces at most $1$ ulp in $v y_2$, keeping $rho_"RG" = O(u_m)$ rather than $1 / 2$; when $1 / epsilon$ overflows to infinity, #name("BEMBordered") falls back automatically to direct LU or SVD.)
]

#drawing("bordered_stability", placement: none, width: 100%, caption: [Single-precision (`Float32`) normwise Rigal–Gaches backward error (left) and state error $|y + 1|$ (right, where $(y, lambda)$ denote the two unknowns $(x, y)$ of @thm-f32-bem on $M = mat(epsilon, 1; 1, 0)$ with right-hand side $(1 - epsilon, -1)$) as $epsilon$ decreases from $1$ to $10^(-8)$. Doolittle block elimination (BED) degrades linearly as $u_m / epsilon$; Crout block elimination (BEC) fails at $epsilon = 10^(-8)$ (matching BED at #number("bedF32Error")); mixed block elimination (BEM) agrees row by row with direct factorization, staying between $0$ and $1.064 times 10^(-8)$ and reaching #number("bemF32Error") at $epsilon = 10^(-8)$.]) <fig-bordered_stability>

#numbers-table("bordered_table")

Because of @thm-f32-bem and the measurements in @fig-bordered_stability, #name("BEMBordered") is the default linear solver throughout `WaveContinuation`. For wider borders ($m gt.eq.slant 2$, as arise with multiple symmetry slices, Hamiltonian unfoldings, or coupled problems), #name("BEMBordered") applies the recursive mixed block elimination (BEMW) algorithm of @Govaerts1993, Section 3, and @Govaerts2000, Section 3.6.3, pp. 65–66, peeling one border column and row at a time while automatically falling back to direct LU or SVD factorization of the full bordered matrix (and exposing #name("singular_core_solve") explicitly) whenever $A$ is numerically singular or the Schur denominator cancels.

== Matrix-free Krylov bordered solvers and two-level preconditioning

For large two-dimensional or high-resolution spectral grids where forming $A$ densely is prohibitive, #name("KrylovBordered") applies right-preconditioned restarted GMRES with modified Gram–Schmidt reorthogonalization (@Saad1986, pp. 859–862) directly to the bordered linear system with matrix $M$, using only matrix–vector actions $v mapsto A v$. Because an unpreconditioned Krylov iteration stalls when $A$ is stiff or nearly singular, #name("TwoLevelBorderedPreconditioner") splits out a leading block of $A$ and pairs its preconditioner with an enlarged Schur complement absorbing the remaining state rows and the borders, following the block-preconditioning framework of @ADijkstra2014, pp. 16–17, Eqs. (3.24)–(3.26).
