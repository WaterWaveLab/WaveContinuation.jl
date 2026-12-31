<!-- Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org) -->

# Changelog

All notable changes to `WaveContinuation.jl` are recorded in this file, following Semantic Versioning and Keep a Changelog conventions.

## [0.1.3] - 2026-12-31

### Changed

Collect Linux stable test coverage via `Pkg.test(coverage = true)` with Codecov
upload in GitHub Actions and prepare untagged registration for Julia's `General`
registry.

## [0.1.2] - 2026-12-30

### Fixed

The wave tests, tutorial and measurement scripts now add the diagonal and
dense parts of the Jacobian with ordinary matrix addition. This preserves
the coupling between modes that a fused broadcast lost on Julia 1.14.0-rc2.
Two checks compare Jacobian products with the corresponding residuals.

## [0.1.1] - 2026-12-30

### Added

The four worked tutorials (`tutorial-folds`, `tutorial-anm`, `tutorial-branching`, and `tutorial-waves`) now ship eight new static SVG illustrations (`tut_folds_geometry`, `tut_folds_bratu_bem`, `tut_anm_pade_pole`, `tut_anm_bratu_jet`, `tut_branching_transcritical`, `tut_branching_deflation`, `tut_waves_whitham`, and `tut_waves_bernoulli`) and four synchronized animations (`tut_folds_anim`, `tut_anm_anim`, `tut_branching_anim`, and `tut_waves_anim`) generated directly from `WaveContinuation.jl` runs (`docs/measure_tutorials.jl` and `docs/plots/draw_tutorials.py`), combining looping house-style GIFs on the online pages with four-panel static key-frame SVG montages in the 77-page Typst manual.

## [0.1.0] - 2026-12-29

The initial release establishes the Layer 0 one-parameter algebraic continuation engine for the WaterWaveLab Julia ecosystem with runtime dependencies limited to `WaterWaveBase` and `LinearAlgebra`.

### Added

The package introduces COCO-style staged problem construction through `ZeroProblem`, `MonitorFunction`, `add_monitor`, `fix_monitor`, `activate_monitor`, `glue_problems`, `problem_dimension`, and `unpack_staged_state`, together with `EuclideanMetric` and `WeightedMetric` and direct interoperability with `WaterWaveBase` problem factories and `PrecisionPolicy`.

Bordered linear algebra provides `DirectBordered`, `BEDBordered`, `BECBordered`, `BEMBordered` (one-border BEM and recursive multi-border BEMW with automatic rank-aware fallback and iterative refinement), matrix-free right-preconditioned `KrylovBordered` GMRES with `TwoLevelBorderedPreconditioner`, reusable `BorderedFactorization` caches (`factorize_bordered`, `bordered_solve`), exact `singular_core_solve`, and `rigal_gaches_error` backward-error diagnostics.

Predictor-corrector continuation (`PALC`) supports both `PseudoArclengthCorrector` and `MoorePenroseCorrector`, four adaptive step controllers (`ContentController`, `AutoController`, `AllgowerGeorgController`, and `CocoAtlasController`), boundary, terminal, and special monitor event location, and online fold and simple branch-point detection.

High-order asymptotic-numerical continuation (`ANM`) pairs native generic-precision `ContinuationJet` Taylor arithmetic with one bordered factorization per arc, Gram–Schmidt simultaneous `vector_pade` rational extensions, Bairstow generic-precision `pade_roots` pole location, `evaluate_arc`, `evaluate_arc_derivative`, and the corrected `anm_bifurcation_indicator`.

Singularity refinement, branch switching, symmetry handling, and disconnected-branch discovery include `locate_fold` (`:minimal_bordered` and `:moore_spence`), `locate_branch_point`, `branch_directions`, `switch_branch` (`:algebraic`, `:transverse`, and `:desingularized`), `SymmetryFreezer` (`freeze_symmetry`, `symmetry_slice_matrix`, `update_symmetry_reference`), `HamiltonianUnfolding` (`unfold_hamiltonian`), variational diagnostics (`branch_derivative`, `turning_points`, `energy_momentum_ratio`), and operator deflation (`DeflationOperator`, `deflation_factor`, `deflated_residual`, `deflated_newton`, and `deflated_continuation`).

Complete synchronized documentation ships as a downloadable Typst mathematical manual and searchable online pages with plain-text copies, four progressive five-act assertion-checked tutorials, an eight-formulation continuation catalogue, and full generic-precision test coverage across `Float32`, `Float64`, `Double64`, and 256-bit `BigFloat` on Julia 1.10 and 1.13.
