# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)
TOOL ?= $(if $(wildcard ../WaterWaveDocs/build.jl),$(abspath ../WaterWaveDocs),$(error Set TOOL to the absolute path of WaterWaveDocs))
JULIA ?= julia
PYTHON ?= python3
export JULIA_LOAD_PATH := @:@stdlib
export OMP_NUM_THREADS = 1
export OPENBLAS_NUM_THREADS = 1
export JULIA_NUM_THREADS = 1
export RAYON_NUM_THREADS = 1
PAGES = index tutorial-folds tutorial-anm tutorial-branching tutorial-waves models bordered palc anm singularities deflation symmetries
.NOTPARALLEL:
.PHONY: docs check measure figures tutorials test
docs check:
	$(JULIA) --startup-file=no -O0 --project="$(TOOL)" "$(TOOL)/build.jl" $@ $(PAGES)
tutorials:
	$(JULIA) --startup-file=no --project=. docs/examples/tut_folds.jl
	$(JULIA) --startup-file=no --project=. docs/examples/tut_anm.jl
	$(JULIA) --startup-file=no --project=. docs/examples/tut_branching.jl
	$(JULIA) --startup-file=no --project=. docs/examples/tut_waves.jl
measure:
	$(JULIA) --startup-file=no --project=. docs/measure.jl
	$(JULIA) --startup-file=no --project=. docs/measure_tutorials.jl
	$(MAKE) figures
figures:
	$(PYTHON) -B docs/plots/draw.py
	$(PYTHON) -B docs/plots/draw_tutorials.py
test:
	$(JULIA) --startup-file=no --project=test test/runtests.jl
