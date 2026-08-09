# -*- coding: utf-8 -*-
"""
Node-count gallery — how the fitted surface changes as nodes are added.

Fits the same ridged test surface as ``RBF_vs_EBF.py``
(``example_utils.test_func``) at seven node counts, for two basis functions
chosen from opposite ends of the growing/decaying axis:

- ``multiquadric`` — **growing** (phi increases with distance).  Every node
  influences every point, so local features are built by cancellation
  between nodes.  There is no way to raise a private spike over a single
  data point.
- ``matern52`` — **decaying** (phi -> 0 with distance).  Each node owns a
  neighborhood and acts as a local feature in its own right, so with one
  node per sample every point can get its own bump.

The sample count is fixed at 256 for every panel, so the sweep ends at one
node per sample — the classical RBF interpolation limit, and far past the
point where the EBF is over-parameterized (each node carries
``1 + n_dims + n_dims(n_dims+1)/2 = 6`` parameters in 2-D, so 256 nodes is
1539 parameters against 256 observations).

**Noise is essential to this experiment.**  The test surface is a smooth
swell plus one ridge; without noise there is no high-frequency texture to
chase, surplus nodes simply re-resolve the same smooth shape, and nothing
overfits at any node count.

**So is deep convergence.**  At a short step budget the models never reach
capacity — training RMSE stays above the noise floor — and every basis looks
equally well behaved, because the optimizer stopped before the basis's
character could show.  The default of 80 000 steps is what makes the
comparison meaningful, and it is why a full run takes on the order of an
hour and a half.

Read the training RMSE against the printed noise sigma: a model that has
started fitting noise sits **below** it.

Two figures are written to ``docs/assets/``:

``node_count_gallery.png``
    The surfaces themselves, one row per basis.
``node_count_error.png``
    Train and test RMSE against node count, one panel per basis.

Both are embedded in the README and are **not checked into the repository** —
the gallery is a wide 8-column figure and the committed copy was over a
megabyte.  Run this script once to generate them.

Usage
-----
    python examples/node_count_gallery.py --save-only
    python examples/node_count_gallery.py --steps 8000 --save-only   # quick look
    python examples/node_count_gallery.py --noise 0.10 --save-only
    python examples/node_count_gallery.py --dpi 130 --save-only      # print res

Because a full run is slow, ``--cache runs/nodes.npz`` stores the fitted
surfaces so the figures can be re-styled or re-rendered at another ``--dpi``
without refitting.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

import ebf
from ebf.linear_solve import refit_amplitudes
from example_utils import (test_func, sample_test_func, make_grid,
                           hull_mask, contour_panel, ACCENT)

N_POINTS = 256
NODE_COUNTS = (4, 8, 16, 32, 64, 128, 256)
BASES = ('multiquadric', 'matern52')
FAMILY = {'multiquadric': 'growing', 'matern52': 'decaying'}

# Output resolution.  The gallery is an inherently wide figure (8 columns,
# ~21.6 in), so dpi drives the file size hard: it lands near 1800 px across at
# 85 dpi and near 2800 px — and ~1.4 MB — at 130.  GitHub renders README
# images at roughly 880 px, so 85 is already oversampled for the page while
# staying sharp when opened full size.  Raise it with --dpi for print.
GALLERY_DPI = 85
ERROR_DPI = 130

TEST_COLOR = {'multiquadric': '#1f4e79', 'matern52': '#8c2d04'}
TRAIN_COLOR = {'multiquadric': '#6a9ec9', 'matern52': '#e08214'}


def fit_one(X_pts, z_pts, basis, n_nodes, grid_pts, n_grid, steps, seed):
    """Train one model; also re-solve its amplitudes in closed form.

    Returns the trained surface plus both training RMSEs.  The refit value
    is not plotted by default but is printed, because it bounds what the
    learned node geometry can do: if the trained model's RMSE is far above
    the refit's, training stopped short of capacity and any conclusion about
    the *basis* is really a conclusion about the step budget.
    """
    t0 = time.time()
    model = ebf.EBF(n_nodes=n_nodes, basis=basis)
    model.fit(
        X_pts, z_pts,
        steps=steps,
        var_weight=0.01,        # light node spread, as in RBF_vs_EBF.py
        verbose=False,
        seed=seed,
    )
    z_trained = model.predict(grid_pts).reshape(n_grid, n_grid)
    train_trained = float(np.sqrt(np.mean((z_pts - model.predict(X_pts))**2)))

    In = ((X_pts - model._offset[:-1]) * model._scale[:-1]).astype(np.float32)
    Out = ((z_pts - model._offset[-1]) * model._scale[-1]).astype(np.float32)
    train_refit = refit_amplitudes(model._model, In, Out) / model._scale[-1]
    z_refit = model.predict(grid_pts).reshape(n_grid, n_grid)

    return (z_trained, z_refit, train_trained, train_refit,
            time.time() - t0)


# ------------------------------------------------------------------
# Figures
# ------------------------------------------------------------------

def _save(fig, out, dpi):
    """Write a figure and report its size — these land in the repo."""
    fig.savefig(out, dpi=dpi, bbox_inches='tight',
                pil_kwargs={'optimize': True})
    print(f"Saved to {out}  [{out.stat().st_size / 1024:.0f} KB, {dpi} dpi]")


def plot_gallery(results, xx, yy, z_true, X_pts, outside, args, sigma, out):
    """One row per basis: the fitted surface at each node count."""
    levels = np.linspace(float(z_true.min()), float(z_true.max()), 25)

    n_col = len(NODE_COUNTS) + 1
    fig = plt.figure(figsize=(2.7 * n_col, 3.05 * len(BASES) + 1.6))
    gs = fig.add_gridspec(len(BASES), n_col, hspace=0.24, wspace=0.07,
                          left=0.072, right=0.925, top=0.795, bottom=0.03)

    cf = None
    for row, basis in enumerate(BASES):
        ax_truth = fig.add_subplot(gs[row, 0])
        contour_panel(ax_truth, xx, yy, z_true, levels, samples=X_pts,
                      legend=False, title_size=11,
                      title='Ground truth\n(noisy samples shown)'
                            if row == 0 else 'Ground truth')
        ax_truth.set_ylabel(f'{basis}\n({FAMILY[basis]})',
                            fontsize=12, labelpad=10)
        ax_truth.set_xticks([])
        ax_truth.set_yticks([])

        for col, n_nodes in enumerate(NODE_COUNTS):
            ax = fig.add_subplot(gs[row, col + 1])
            z, test, train = results[(basis, n_nodes, 'trained')]
            z_masked = np.where(outside, np.nan, z)
            cf = contour_panel(ax, xx, yy, z_masked, levels, z_full=z,
                               legend=False, title_size=10,
                               title=f'{n_nodes} nodes\n'
                                     f'test {test:.2f} · train {train:.2f}')
            ax.set_xticks([])
            ax.set_yticks([])

    cax = fig.add_axes([0.937, 0.06, 0.008, 0.68])
    fig.colorbar(cf, cax=cax)

    fig.suptitle(
        'EBF node-count sweep — does a growing basis resist overfitting '
        'that a decaying basis does not?',
        fontsize=15, y=0.982)
    fig.text(
        0.5, 0.895,
        f'{N_POINTS} samples of the ridged test surface with '
        f'{args.noise:.0%} noise (sigma = {sigma:.2f}) · '
        f'{args.steps:,} steps · var_weight=0.01\n'
        f'test RMSE against the noise-free truth inside the convex hull, '
        f'train RMSE against the noisy samples — a model that has started '
        f'fitting noise shows train RMSE below sigma = {sigma:.2f}\n'
        f'the rightmost column is one node per sample: '
        f'{NODE_COUNTS[-1] * 6 + 3} parameters for {N_POINTS} observations',
        ha='center', va='center', fontsize=11)

    _save(fig, out, args.dpi)


def plot_error_curves(results, args, sigma, out):
    """Train and test RMSE against node count, one panel per basis."""
    fig, axes = plt.subplots(1, len(BASES), figsize=(13, 5.2), sharey=True)

    # Shared y-limits with headroom below, so the "best" callouts have room
    # and do not clip off the axes.  Computed from the data because the
    # range shifts a lot with --steps and --noise.
    every = [v for b in BASES for n in NODE_COUNTS
             for v in results[(b, n, 'trained')][1:3]]
    y_lo, y_hi = min(every + [sigma]), max(every)

    for ax, basis in zip(np.atleast_1d(axes), BASES):
        test = [results[(basis, n, 'trained')][1] for n in NODE_COUNTS]
        train = [results[(basis, n, 'trained')][2] for n in NODE_COUNTS]

        # Below the noise floor the model is fitting noise, not signal.
        ax.axhspan(0, sigma, color=ACCENT, alpha=0.07, zorder=0)
        ax.axhline(sigma, color=ACCENT, lw=1.2, ls=':', zorder=1,
                   label=f'noise sigma = {sigma:.2f}')

        ax.plot(NODE_COUNTS, train, 'o--', color=TRAIN_COLOR[basis],
                lw=1.8, ms=6, label='train (noisy samples)')
        ax.plot(NODE_COUNTS, test, 'o-', color=TEST_COLOR[basis],
                lw=2.4, ms=7, label='test (noise-free truth)')

        best = int(np.argmin(test))
        ax.annotate(f'best: {NODE_COUNTS[best]} nodes\n{test[best]:.2f}',
                    xy=(NODE_COUNTS[best], test[best]),
                    xytext=(0, -42), textcoords='offset points',
                    ha='center', fontsize=9,
                    arrowprops=dict(arrowstyle='->', lw=1.0,
                                    color=TEST_COLOR[basis]))

        ax.set_xscale('log', base=2)
        ax.set_yscale('log')
        ax.set_ylim(y_lo * 0.45, y_hi * 1.35)
        ax.set_xticks(NODE_COUNTS)
        ax.set_xticklabels([str(n) for n in NODE_COUNTS])
        ax.set_xlabel('number of nodes')
        ax.set_title(f'{basis} ({FAMILY[basis]})', fontsize=12)
        ax.grid(True, which='both', alpha=0.25)
        ax.legend(fontsize=9, loc='upper right')

    np.atleast_1d(axes)[0].set_ylabel('RMSE')

    fig.suptitle(
        f'EBF error vs node count  —  {N_POINTS} samples, '
        f'{args.noise:.0%} noise, {args.steps:,} steps\n'
        f'the shaded band is below the noise floor: a train RMSE in it means '
        f'the model is fitting noise',
        fontsize=13, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _save(fig, out, ERROR_DPI)


# ------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--steps', type=int, default=80000,
                   help='optimizer steps per fit (default 80000 — deep '
                        'convergence; a full sweep takes ~1.5 h)')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--n-grid', type=int, default=140)
    p.add_argument('--noise', type=float, default=0.05,
                   help='additive sample noise as a fraction of the surface '
                        "std (default 0.05). 0 reproduces the example's "
                        'noise-free data, where nothing overfits')
    p.add_argument('--cache', default=None,
                   help='npz path to cache/reuse the fitted grids, so the '
                        'figures can be re-styled without refitting')
    p.add_argument('--dpi', type=int, default=GALLERY_DPI,
                   help=f'resolution of the gallery figure (default '
                        f'{GALLERY_DPI}, sized for the README; raise it for '
                        f'print)')
    p.add_argument('--save-only', action='store_true',
                   help='skip the interactive window')
    args = p.parse_args()

    # --- Samples and evaluation grid (same surface as RBF_vs_EBF.py) ---
    X_pts, z_clean = sample_test_func(N_POINTS, seed=args.seed)
    xx, yy, grid_pts = make_grid(args.n_grid)
    z_true = test_func(xx, yy)

    sigma = args.noise * float(np.std(z_clean))
    rng = np.random.default_rng(args.seed + 777)
    z_pts = z_clean + rng.normal(0.0, sigma, size=z_clean.shape)

    # Scored against the NOISE-FREE truth throughout: chasing noise moves the
    # surface away from the truth, which is exactly the signal we want.
    # Only inside the convex hull — both bases extrapolate freely outside it
    # and that would dominate the error.
    outside = hull_mask(X_pts, xx, yy)
    inside = ~outside

    # --- Fit the whole grid of models (cached — the 256-node fits are slow) ---
    results = {}
    cache = Path(args.cache) if args.cache else None
    # Anything that changes the fits invalidates the cache — a stale reuse
    # here would silently plot the wrong experiment.
    meta = np.array([args.noise, args.steps, args.seed, N_POINTS,
                     args.n_grid], dtype=np.float64)
    if cache is not None and cache.exists() and \
            np.array_equal(np.load(cache).get('meta'), meta):
        blob = np.load(cache)
        for basis in BASES:
            for n_nodes in NODE_COUNTS:
                for mode in ('trained', 'refit'):
                    k = f'{basis}_{n_nodes}_{mode}'
                    results[(basis, n_nodes, mode)] = (
                        blob[k + '_z'], float(blob[k + '_test']),
                        float(blob[k + '_train']))
        print(f"Loaded {len(results)} cached surfaces from {cache}")
    else:
        def score(z):
            return float(np.sqrt(np.mean((z[inside] - z_true[inside]) ** 2)))

        print(f"noise sigma = {sigma:.3f}   "
              f"({args.steps:,} steps x {len(BASES) * len(NODE_COUNTS)} fits "
              f"— this takes a while)")
        total = len(BASES) * len(NODE_COUNTS)
        done = 0
        for basis in BASES:
            for n_nodes in NODE_COUNTS:
                z_tr, z_rf, train_tr, train_rf, dt = fit_one(
                    X_pts, z_pts, basis, n_nodes, grid_pts, args.n_grid,
                    args.steps, args.seed)
                results[(basis, n_nodes, 'trained')] = (z_tr, score(z_tr),
                                                        train_tr)
                results[(basis, n_nodes, 'refit')] = (z_rf, score(z_rf),
                                                      train_rf)
                done += 1
                print(f"[{done:2d}/{total}] {basis:13s} n={n_nodes:<4d} "
                      f"trained: train={train_tr:7.3f} test={score(z_tr):8.3f}"
                      f"   refit: train={train_rf:7.3f} "
                      f"test={score(z_rf):8.3f}   ({dt:.0f}s)", flush=True)
        if cache is not None:
            blob = {'meta': meta}
            for (basis, n, mode), (z, test, train) in results.items():
                k = f'{basis}_{n}_{mode}'
                blob[k + '_z'] = z
                blob[k + '_test'] = test
                blob[k + '_train'] = train
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache, **blob)
            print(f"Cached surfaces to {cache}")

    # --- Figures ---
    assets = Path(__file__).parent.parent / 'docs' / 'assets'
    assets.mkdir(parents=True, exist_ok=True)

    plot_gallery(results, xx, yy, z_true, X_pts, outside, args, sigma,
                 assets / 'node_count_gallery.png')
    plot_error_curves(results, args, sigma,
                      assets / 'node_count_error.png')

    # --- Summary table, so the visuals have numbers behind them ---
    print(f"\nnoise sigma = {sigma:.3f}   "
          f"(train RMSE below this means the model is fitting noise)")
    print(f"{'':>8s} " + ' '.join(f'{b:^31s}' for b in BASES))
    print(f"{'n_nodes':>8s} " +
          ' '.join(f"{'train':>7s} {'test':>7s} {'rf_train':>7s} "
                   f"{'rf_test':>7s}" for _ in BASES))
    for n in NODE_COUNTS:
        cells = []
        for b in BASES:
            _z, test, train = results[(b, n, 'trained')]
            _zr, rf_test, rf_train = results[(b, n, 'refit')]
            cells.append(f'{train:7.3f} {test:7.3f} {rf_train:7.3f} '
                         f'{rf_test:7.3f}')
        print(f'{n:8d} ' + ' '.join(cells))

    if not args.save_only and '--save-only' not in sys.argv:
        plt.show()


if __name__ == '__main__':
    main()
