<!-- Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org) -->

# Read and repeat the examples

Start in the `WaveContinuation` directory. Place `WaterWaveDocs` beside this library or export `TOOL` with its absolute path. The build uses GNU Make, Julia 1.10 or later, Documenter 1.20.0, Pandoc 3.7.0.2, and Typst 0.15.1.

## Build the book and the pages

Prepare the documentation tool environment once per Julia version, instantiate this library, and build both editions locally.

```sh
julia --startup-file=no --project="${TOOL:-../WaterWaveDocs}" -e 'using Pkg; Pkg.instantiate()'
julia --startup-file=no --project=. -e 'using Pkg; Pkg.instantiate()'
make docs
make check
```

Open `docs/build/manual.pdf`, `docs/build/index.html`, `docs/build/index.md`, or `docs/build/llms.txt`. Every HTML page has a plain-text Markdown twin and a matching entry in the plain-text reading list. The build executes every program in `docs/examples/` both independently and sequentially in a single Julia session, runs all Julia docstring doctests, compiles the Typst manual from `docs/manual/manual.typ`, and verifies every cross-reference, anchor, link, citation, model entry, and shared number or table.

## Repeat the tutorials, measurements and figures

Run `make tutorials` to execute all four progressive five-act tutorials standalone with assertions. Run `make measure` before `make docs check` to regenerate all twelve CSV tables in `docs/data/`, refresh `docs/numbers.json` and `docs/notation.json`, and redraw all five SVG figures in `docs/figures/` from scratch. Redrawing the figures requires Python 3 with NumPy and Matplotlib and uses the bundled `docs/plots/house_style.py` module with zero external style dependencies.

```sh
make tutorials
make measure
make docs
make check
```

The saved tables in `docs/data/` cover the Bratu fold continuation and second-order grid convergence (`bratu_branch.csv`, `bratu_convergence.csv`), single-precision bordered elimination stability (`bordered_comparison.csv`), simultaneous vector Padé continuation and S-curve factorization efficiency (`anm_pade_arc.csv`, `scurve_comparison.csv`), pitchfork branch switching and disconnected isola discovery (`pitchfork.csv`, `deflation_isola.csv`), and the nonlinear water-wave benchmarks covering periodic Whitham waves, deep-water Babenko–Stokes waves, and solitary Babenko Euler waves (`whitham_branch.csv`, `whitham_profiles.csv`, `stokes_branch.csv`, `solitary_euler.csv`, `solitary_refinement.csv`).
