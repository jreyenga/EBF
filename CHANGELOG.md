# Changelog

All notable changes to this project are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed — Breaking

- **`huber_delta` and `tukey_c` are now a single `outlier_threshold` parameter** on
  `EBF.fit()` and `run()`. The old names have been removed; passing either raises
  `TypeError`. Only one was ever read — the training loop picks by `loss_type` and
  ignores the other, so `huber_delta=0.4` with `loss_type='tukey'` was silently doing
  nothing. Behavior is otherwise identical: `'auto'` still resolves to the classical
  constant for the loss in use (`1.345σ` for Huber, `4.685σ` for Tukey), and the
  `'<k>sigma'` and fixed-float forms are unchanged. See ADR-016.

  ```python
  # before
  model.fit(X, y, loss_type='huber', huber_delta='2sigma')
  model.fit(X, y, loss_type='tukey', tukey_c='3sigma')
  # after
  model.fit(X, y, loss_type='huber', outlier_threshold='2sigma')
  model.fit(X, y, loss_type='tukey', outlier_threshold='3sigma')
  ```

  Saved checkpoints are unaffected — thresholds are training-time hyperparameters and
  were never serialized. Note that a `'<k>sigma'` spec is not comparable across losses:
  `'3sigma'` is aggressive for Huber and lenient for Tukey.

## [0.2.0] — 2026-08-09

First release published to PyPI — `pip install ebf`.

### Added

- **`ebf.linear_solve`** — closed-form least-squares solve for the model's linear block.
  With node positions and ellipsoid matrices held fixed, an EBF model is *linear* in
  `a1`, `b1` and `b2`, so the optimal amplitudes follow from one `lstsq` call rather than
  gradient descent. Provides `basis_columns`, `design_matrix`, `solve_linear_block`,
  `refit_amplitudes` and `node_importance`.
- **`EBF.get_node_importance(X, y)`** — per-node leave-one-out importance *with amplitude
  refit*, in original output units. The refit matters: with a growing basis
  (`multiquadric`, `cubic`, …) nodes represent local features by cancelling against one
  another, so simply zeroing a node's amplitude vastly overstates its importance.
- **`examples/node_count_gallery.py`** — how overfitting from surplus nodes depends on the
  basis family, swept from 4 nodes to one node per sample. Growing bases build local
  features by cancellation between nodes and stay flat past their optimum (`multiquadric`:
  1.01× penalty at one node per sample); decaying bases give each node a private
  neighborhood and interpolate the noise (`matern52`: 7.2×, with training RMSE at a fifth
  of the noise floor). Backs the new
  [How many nodes?](README.md#how-many-nodes-it-depends-on-the-basis) section, which
  qualifies the existing 1/3-to-1/2 node-count guidance for decaying bases.

- **Sigma-relative threshold specs.** `huber_delta` and `tukey_c` now accept a
  `'<k>sigma'` string (e.g. `'1.0sigma'`, `'3 * sigma'`) in addition to `'auto'` and a
  fixed float. This keeps the adaptive, residual-calibrated threshold of `'auto'` while
  letting you set the tuning constant K yourself — previously the only way to change K
  was to give up adaptivity entirely and pin an absolute threshold. `'auto'` remains the
  default and is unchanged (`1.345σ` for Huber, `4.685σ` for Tukey). See ADR-015.

### Changed

- **Packaging.** `pandas` and `openpyxl` are used only by the example scripts and moved
  out of the runtime dependencies into an `examples` extra (`pip install "ebf[examples]"`).
  `numpy` is now declared explicitly rather than inherited from TensorFlow. Dependency
  floors are set to the versions the test suite runs against (TensorFlow `>=2.21`) rather
  than the oldest that might work; they will be lowered as older versions are verified.
- **`ebf.__version__`** is now exposed, read from the installed package metadata.

## [0.1.0] — 2026-08-07

First public release.

### Added

- **`EBF` class** — the primary API: `fit`, `predict`, `get_nodes`, `get_ellipsoids`,
  `save`, `load`.
- **Per-node learnable ellipsoids.** Each node carries its own positive-definite matrix
  `Aᵢ = LᵢLᵢᵀ + εI`, so the distance metric is inferred from the data rather than assumed
  Euclidean. Works in any number of input dimensions.
- **12 basis functions** via the `BASIS_FUNCTIONS` registry — `multiquadric` (default),
  `gaussian`, `linear`, `quadratic`, `cubic`, `thin_plate`, `inv_multiquadric`,
  `inv_quadratic`, `matern32`, `matern52`, `cosh`, `inv_cosh`.
- **Robust losses.** `loss_type='huber'` downweights outliers and `loss_type='tukey'`
  rejects them; both self-calibrate to the residual noise floor when `huber_delta` /
  `tukey_c` are left at `'auto'`.
- **Smoothness controls.** `var_weight` (node spread regularization) and
  `ellipsoid_weight` (ellipsoid shape penalty).
- **Early stopping.** Optional `val_fraction` validation split with `patience` and
  best-weight restore, plus a `loss_threshold` convergence cutoff.
- **Automatic data standardization.** Inputs and outputs are scaled internally;
  predictions return in original units.
- **Visualization and export** (`ebf.viz`) — `convergence_plot`, `correlation_plot`,
  `residual_plot`, `contour_plot_2d`, `summary_plot_3d`, `eval_grid`, `export_grid`
  (CSV and NPZ).
- **Save/load** via `tf.train.Checkpoint` with a JSON sidecar carrying the basis
  configuration and Scale/Offset values.
- **Functional API** — `run()` and `run_points()` for callers managing their own state.
- **Documentation** — MkDocs site covering the algorithm, basis function gallery, loss
  types, visualization, API reference, and two annotated worked examples.
- **Examples** — `RBF_vs_EBF.py`, `node_ellipsoids.py`, `comp_map_ebf.py`, `1d_fit.py`,
  `loss_comparison.py`, and two gallery scripts. `make_docs_figures.py` regenerates every
  figure used in the README and docs.
- **Test suite** — 121 pytest tests across the model, training loop, and `EBF` class.

### Notes

- Built on native TensorFlow 2 (`tf.Module` + `GradientTape`). No TensorFlow 1
  compatibility shims remain.
- Architecture decisions are recorded in [`docs/design/DECISIONS.md`](docs/design/DECISIONS.md);
  several document changes that look like safe simplifications but are not.

[0.2.0]: https://github.com/jreyenga/EBF/releases/tag/v0.2.0
[0.1.0]: https://github.com/jreyenga/EBF/releases/tag/v0.1.0
