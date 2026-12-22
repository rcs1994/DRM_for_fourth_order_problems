# drm_nd — Deep Ritz Method for the biharmonic equation on (0,1)^d, d = 2, 3

One code base for all boundary conditions, driven by YAML files plus command-line options. Every run writes
to its own folder, so runs can go in parallel on several GPUs. Plan and background:
`claude/3d_experiments_plan.md` in the DRM-biharmonic project.

## Problems (names used in the code)

| code name          | boundary conditions                   | energy        | paper draft 20_09_26 (Sec. 4 / 3D exp.) | old numbering (Sec. 5-7, 2D exp.) |
|--------------------|---------------------------------------|---------------|------------------------------------------|-----------------------------------|
| `clamped`          | u = g0, du/dn = g1 (H^{3/2}, H^{1/2} penalties) | 1/2 \|Δv\|²   | P1                                | P1                                |
| `simply_supported` | u = g0 (penalty), Δu = g2 (natural)   | 1/2 \|Δv\|²   | P2                                       | P3                                |
| `cahn_hilliard`    | du/dn = g1 (penalty), d(Δu)/dn = g3 (natural); constant by point value or mean | 1/2 \|Δv\|² | P3 | P4 |
| `neumann_type`     | u = g0 (penalty), d²u/dn² = g2 (natural) | 1/2 \|D²v\|² | 3D experiments "P4" (not in Sec. 4) | P2                             |

The loss formulas are those of `DRM_Codes_Dec2026/Codes_3D/*/pde.py`, written for any d (`drm/problems.py`).

## Layout

    run.py           one run (all options: python run.py --help)
    make_runs.py     writes a sweep: sweeps/<name>/commands.txt and one worker_<k>.sh per GPU
    collect.py       gathers runs/<name>/ into all_runs.csv and summary.csv (mean/std/min/max over seeds)
    plots.py         figures from run folders: slices (exact / computed / error), error vs lambda,
                     error vs training time (python plots.py --help)
    config/base.yaml             defaults
    config/regression/*.yaml     settings of the Dec 2026 3D runs (Phase 2)
    drm/exact.py     exact solutions (sympy -> torch): u, derivatives, f = Δ²u, boundary data
    drm/sampling.py  random or Gauss-Legendre points in the cube and on its faces
    drm/model.py     tanh network, derivatives by autograd
    drm/problems.py  the four penalized losses
    drm/training.py  Adam, then L-BFGS with continuation in lambda
    drm/metrics.py   errors (L2, H1, H2 seminorms, Laplacian, H2, the problem's ||.||_*)
    tests/checks.py  checks to run before GPU runs

## Before the first GPU run

    python tests/checks.py        # CPU, a few minutes; must end with ALL CHECKS PASSED

It checks (1) the exact solutions' derivatives and f = Δ²u against autograd, (2) every penalty is ~0 at the
exact u, (3) the derivative of each loss at the exact u is ~0 in admissible directions (this tests the signs
of the natural boundary terms; flipping a sign is shown to be detected), (4) a tiny run of each problem.

## Phase 2: regression check (old solution sin·sin·sin/(2π²), old settings)

    python make_runs.py --name regression --regression --seeds 0-2 --gpus 0,1,2,3
    # neumann_type once more with random points instead of Gauss-Legendre:
    python make_runs.py --name regression_mc --regression --problems neumann_type --seeds 0-2 --gpus 0 \
        --extra "--sampling random --n-int 10000 --n-bdry 20000 --tag random"
    for f in sweeps/regression/worker_*.sh; do bash $f > $f.log 2>&1 & done
    python collect.py runs/regression --compare-old

## Phase 4 sweeps (new exact solution exp(-4|x-c|²), c = (0.4, 0.5, 0.6))

    python make_runs.py --name runA --exacts gaussian --ch-constraints point mean --seeds 0-4 --gpus 0,1,2,3
    python make_runs.py --name runB --problems clamped simply_supported cahn_hilliard --exacts gaussian \
        --seeds 0-2 --final-lambdas 200,800,3200,12800,51200,204800 --continuation 200,4,50,400 --gpus 0,1,2,3

## Figures

    python plots.py slices  runs/pilot --seed 0 --exact gaussian --out figs/pilot_slices.pdf
    python plots.py history runs/pilot --seed 0 --exact gaussian --out figs/pilot_history.pdf
    python plots.py lambda  runs/runB --metric L2_rel --out figs/error_vs_lambda.pdf

Each problem keeps the same color in every figure. `--metric` takes any relative error in errors.json
(e.g. `star_rel`, the norm the main theorem bounds).

## Conventions and notes

* Run folder name: `<problem>_d<d>_<exact>_<sampling>[_<ch constraint>]_lam<final lambda>[_<tag>]_seed<seed>`.
  A run with an existing `errors.json` is skipped; `--overwrite` redoes it.
* The seed fixes both the network initialization and the training points.
* L-BFGS "steps": each stage `[lambda, steps]` uses a fresh L-BFGS optimizer and `steps` calls of
  `optimizer.step()`, each with up to `lbfgs_max_iter` (20) inner iterations — the counting used in the
  current 3D text.
* errors.json also holds `energy_gap` = E(u_theta) - E(u) (loss without penalties, Gauss rules) and
  `penalized_gap` (the same at the final lambda). With the boundary conditions met, the energy gap is the
  optimization error in the energy; it can be negative when the network violates them.
* `--init-model <run>/model_final.pt` continues training from saved weights (same seed = same training points);
  `--lbfgs-converge-tol 1e-9` ends the last L-BFGS stage once the loss stops changing.
* The reported model is the final one (no model is selected by its error against the exact solution).
* `H2sum_rel` reproduces the old P1-P3 "relative H2 error": (‖e‖ + |e|₁ + |e|₂) / sqrt(‖u‖² + |u|₁² + |u|₂²).
  It mixes two norms and is kept only for the comparison; use `H2_rel` (or the seminorms) for new results.
* Regression settings for `clamped`: the paper text (3000 Adam epochs, 600 L-BFGS steps, float32); it is not
  known whether v2 or v3 of the old code produced the Dec 2026 numbers.
