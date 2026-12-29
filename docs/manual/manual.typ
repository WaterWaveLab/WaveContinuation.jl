// Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)
#import "/WaterWaveDocs/manual.typ": *
#set cite(form: "prose")
#show: manual.with(
  subtitle: "Following steep nonlinear waves past turns and bifurcations",
  opening: [
    Steady nonlinear water waves do not grow monotonically with propagation speed: on deep water, speed turns before the highest wave and energy turns earlier still, stalling any plain parameter sweep. Below, both adaptive pseudo-arclength continuation (`PALC`) and high-order asymptotic numerical continuation (`ANM`) round the sixty-four-interval Bratu boundary-value fold $lambda_c (64) = #number("bratuN64Load")$, using #number("bratuAnmFactors") matrix factorizations for `ANM` against #number("bratuPalcFactors") for `PALC` at the chosen step cap and tolerance.

    #drawing("bratu_fold", placement: none, width: 92%, caption: [Left: the discretized Bratu branch on sixty-four intervals traced by pseudo-arclength continuation (#number("bratuPalcSteps") steps, cap $0.0375$) and order-twenty asymptotic continuation (#number("bratuAnmArcs") arcs, tolerance $10^(-9)$) around $lambda_c (64) = #number("bratuN64Load")$. Right: second-order convergence of the discrete fold load toward the continuum limit $lambda_c = #number("bratuExactLoad")$.]) <fig-bratu_fold>

    Five mathematical pillars make steady-wave continuation reliable across precisions: backward-stable bordered elimination, adaptive pseudo-arclength and vector-Padé stepping, algebraic singularity refinement and switching, rank-one operator deflation, and symmetry freezing with conservative unfolding. This manual proves each pillar in full alongside a direct conformal-Babenko proof of the Longuet-Higgins variational branch laws (in @symmetries), documents five verified corrections to published formulas, and verifies gravity-wave benchmarks (three turning points on periodic Whitham waves and rising steep branches of deep-water Babenko–Stokes and solitary Euler waves) plus four five-act tutorials; capillary-gravity or multi-parameter extensions use the same staged interface.
  ],
  guide: [
    #v(1.5mm)
    Start with @overview for the notation, quick start, and formulations; read @bordered–@deflation for solvers, arcs, singularities, and deflation, @symmetries–@models for symmetries, water waves, corrections, and models, and @tutorials for four worked tutorials.
  ],
)

= Following wave families past turns <overview>

Every continuation task in this library starts from a smooth system of nonlinear equations

$ F(u, p) = 0, quad F : bb(R)^n times bb(R) arrow.r bb(R)^n, $ <eq-zero-problem>

where $u in bb(R)^n$ collects the discrete wave profile together with any auxiliary scalar unknowns, and $p in bb(R)$ is the active continuation parameter such as wave speed, Froude number, or load. Whenever the partial derivative $F_u (u, p)$ is nonsingular, the implicit function theorem guarantees a unique local solution curve $u = u(p)$. At a fold, however, $F_u (u, p)$ acquires a one-dimensional null space while the full augmented Jacobian $J(u, p) = [F_u (u, p), F_p (u, p)]$ retains full row rank $n$. Parametrizing the curve by arclength $s$ or by a local tangent coordinate $a$ lifts the singularity and turns the fold into an ordinary point of the augmented map, as formulated by @Keller1986, pp. 66–68, and @Dankowicz2013, pp. 42–50.

== First branch in twelve lines <quickstart>

Install Julia 1.10 or later, activate a shared or local environment pointing at `WaveContinuation`, and trace the cubic S-curve $u^3 - u - p = 0$ across both of its exact folds at $p = plus.minus 2 / (3 sqrt(3)) approx plus.minus 0.384900$ in a single call to #name("continue_branch") with #name("ANM").

#example("first")

Every public routine preserves the caller's floating-point element type (`Float32`, `Float64`, 106-bit double-double `Double64`, or arbitrary-precision `BigFloat`) in its returned state vectors and parameters while widening internal inner-product accumulators where needed to avoid cancellation. All coordinates and tolerances remain in the caller's units. When a problem supplies only the residual map $F(u, p)$, the library differentiates it through direction-normalized central finite differences for predictor–corrector methods and through exact truncated power-series arithmetic (`ContinuationJet`) for asymptotic numerical continuation on residuals supporting generic Julia number types. Supplying an analytical Jacobian or a matrix-free directional derivative lowers cost and removes finite-difference truncation error, especially in `Double64` or `BigFloat`.

== Notation and staged structure

The table below fixes the shared dimensionless symbols for the examples and water-wave benchmarks (using `1` for dimensionless quantities; dimensional SI conventions for the free-surface wave formulations are recorded explicitly in @models). Individual chapters introduce standard local symbols (such as the bordered blocks $A, B, C, D$ in @bordered, the projected Hessian $H$ in @singularities, and the deflation metric $Q$ in @deflation) explicitly where they are used.

#notation(key: "continuation")

Following the staged problem architecture of @Dankowicz2013, Chapter 2, the container #name("ZeroProblem") separates the base system @eq-zero-problem from scalar monitor functions $psi_j (u, p)$ attached through #name("add_monitor"). Fixing a monitor with #name("fix_monitor") appends the constraint $psi_j (u, p) - c_j = 0$ to the residual (lowering the expected solution dimension by one while retaining the stored target); releasing an inactive monitor with #name("activate_monitor") removes its equation and restores that degree of freedom, keeping the staged problem codimension one ($n + m$ equations in $n + m + 1$ unknowns). Coupling two or more staged subproblems through shared interface equations is handled by #name("glue_problems").

== Formulations at a glance

Eight canonical formulations organize the library, spanning core numerical continuation algorithms and benchmark nonlinear water-wave equations. The summary list below shows each formulation together with its governing equations and domain of use; full symbol tables, conservation identities, exact seeds, and primary literature credits appear in @models.

#models()

#include "bordered.typ"
#include "continuation.typ"
#include "singularities.typ"
#include "waves.typ"
#include "tutorials.typ"
#pagebreak()
= Julia names and sources
#reference()
#pagebreak()
#heading(level: 2, numbering: none, outlined: false)[Sources]
#bibliography("/refs.bib", style: "/WaterWaveDocs/references.csl", title: none)
