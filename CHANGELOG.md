<!-- Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org) -->

# Changelog

All notable changes to `WaveContinuation.jl` are recorded in this file, following Semantic Versioning and Keep a Changelog conventions.

## [0.1.0] - 2026-12-29

The initial release establishes the Layer 0 one-parameter algebraic continuation engine for the WaterWaveLab Julia ecosystem with runtime dependencies limited to `WaterWaveBase` and `LinearAlgebra`.

### Added

The package introduces COCO-style staged problem construction through `ZeroProblem`, `MonitorFunction`, `add_monitor`, `fix_monitor`, `activate_monitor`, `glue_problems`, `problem_dimension`, and `unpack_staged_state`, together with `EuclideanMetric` and `WeightedMetric` and direct interoperability with `WaterWaveBase` problem factories and `PrecisionPolicy`.

Bordered linear algebra provides `DirectBordered`, `BEDBordered`, `BECBordered`, `BEMBordered` (one-border BEM and recursive multi-border BEMW with automatic rank-aware fallback and iterative refinement), matrix-free right-preconditioned `KrylovBordered` GMRES with `TwoLevelBorderedPreconditioner`, reusable `BorderedFactorization` caches (`factorize_bordered`, `bordered_solve`), exact `singular_core_solve`, and `rigal_gaches_error` backward-error diagnostics.

Predictor-corrector continuation (`PALC`) supports both `PseudoArclengthCorrector` and `MoorePenroseCorrector`, four adaptive step controllers (`ContentController`, `AutoController`, `AllgowerGeorgController`, and `CocoAtlasController`), boundary, terminal, and special monitor event location, and online fold and simple branch-point detection.

High-order asymptotic-numerical continuation (`ANM`) pairs native generic-precision `ContinuationJet` Taylor arithmetic with one bordered factorization per arc, Gram–Schmidt simultaneous `vector_pade` rational extensions, Bairstow generic-precision `pade_roots` pole location, `evaluate_arc`, `evaluate_arc_derivative`, and the corrected `anm_bifurcation_indicator`.

Singularity refinement, branch switching, symmetry handling, and disconnected-branch discovery include `locate_fold` (`:minimal_bordered` and `:moore_spence`), `locate_branch_point`, `branch_directions`, `switch_branch` (`:algebraic`, `:transverse`, and `:desingularized`), `SymmetryFreezer` (`freeze_symmetry`, `symmetry_slice_matrix`, `update_symmetry_reference`), `HamiltonianUnfolding` (`unfold_hamiltonian`), variational diagnostics (`branch_derivative`, `turning_points`, `energy_momentum_ratio`), and operator deflation (`DeflationOperator`, `deflation_factor`, `deflated_residual`, `deflated_newton`, and `deflated_continuation`).

Complete synchronized documentation ships as a downloadable Typst mathematical manual and searchable online pages with plain-text copies, four progressive five-act assertion-checked tutorials, an eight-formulation continuation catalogue, and full generic-precision test coverage across `Float32`, `Float64`, `Double64`, and 256-bit `BigFloat` on Julia 1.10 and 1.13.
