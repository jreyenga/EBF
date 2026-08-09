# -*- coding: utf-8 -*-
"""
Tests for the closed-form linear-block solve (ebf/linear_solve.py).

The central claim under test: with node positions and ellipsoid matrices
held fixed, an EBF model is linear in ``a1``, ``b1`` and ``b2``, so the
optimal amplitudes follow from one least-squares solve.

Run with: python -m pytest tests/test_linear_solve.py
"""
import numpy as np
import pytest
import tensorflow as tf

import ebf
from ebf.basis_functions import BASIS_FUNCTIONS
from ebf.model import EBFModel, DeltaAll, NonEuclidDistance
from ebf.linear_solve import (basis_columns, design_matrix,
                              solve_linear_block, assign_linear_block,
                              refit_amplitudes, node_importance)
from ebf.scaling import compute_scale_offset, scale_data


def _scaled_data(n=60, n_dims=2, seed=0):
    """Small scaled dataset plus a matching untrained model."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, n_dims))
    y = np.sin(X[:, 0]) + 0.5 * X[:, 1] ** 2
    data = np.column_stack([X, y])
    Scale, Offset = compute_scale_offset(data)
    ds = scale_data(data, Scale, Offset)
    return ds[:, :-1].astype(np.float32), ds[:, -1].astype(np.float32)


# ------------------------------------------------------------------
# The linearity contract — the assumption everything else rests on
# ------------------------------------------------------------------

class TestBasisLinearity:
    @pytest.mark.parametrize('basis', sorted(BASIS_FUNCTIONS))
    def test_phi_at_a1_reproduces_forward_pass(self, basis):
        """Phi @ a1 must equal fn(r2, a1) for every registered basis.

        This is the contract basis_columns() depends on. A basis that is
        not elementwise in r2 and linear in a1 would break the closed-form
        solve silently, so it is asserted for all of them.
        """
        In, _Out = _scaled_data()
        model = EBFModel(n_dims=2, n_nodes=6, basis=basis, seed=3)

        Phi = basis_columns(model, In)
        recon = Phi @ model.a1.numpy().astype(np.float64)

        deltas = DeltaAll(tf.constant(In), model.Nodes)
        r2 = NonEuclidDistance(deltas, model.EllipsoidWeights, model.n_dims)
        direct = model._fn(r2, model.a1, model.eps).numpy()

        np.testing.assert_allclose(recon, direct, rtol=1e-4, atol=1e-5)

    @pytest.mark.parametrize('basis', sorted(BASIS_FUNCTIONS))
    def test_full_forward_pass_reconstruction(self, basis):
        """[Phi | X | 1] @ [a1; b1; b2] must equal model(X)."""
        In, _Out = _scaled_data()
        model = EBFModel(n_dims=2, n_nodes=6, basis=basis, seed=3)

        D = design_matrix(model, In)
        c = np.concatenate([model.a1.numpy(), model.b1.numpy(),
                            model.b2.numpy()]).astype(np.float64)
        Y_direct, _, _ = model(In)

        np.testing.assert_allclose(D @ c, Y_direct.numpy(),
                                   rtol=1e-4, atol=1e-5)

    def test_verify_flag_accepts_registered_basis(self):
        In, _Out = _scaled_data()
        model = EBFModel(n_dims=2, n_nodes=5, seed=1)
        basis_columns(model, In, verify=True)   # must not raise

    def test_multi_param_basis_rejected(self):
        """n_params > 1 is not linear in one amplitude vector."""
        In, _Out = _scaled_data()
        model = EBFModel(n_dims=2, n_nodes=5, seed=1)
        model._n_params = 2                      # simulate a future basis
        with pytest.raises(NotImplementedError, match="n_params"):
            basis_columns(model, In)


# ------------------------------------------------------------------
# Optimality of the solve
# ------------------------------------------------------------------

class TestSolveOptimality:
    def test_refit_never_worse_than_trained(self):
        """lstsq is the global optimum of the RMSE term for fixed geometry.

        The ADR-002 and ADR-011 regularizers do not depend on a1/b1/b2, so
        gradient descent on the full loss cannot beat the closed-form
        solution on the data term alone.
        """
        In, Out = _scaled_data()
        model = EBFModel(n_dims=2, n_nodes=8, seed=5)
        ebf.train._train(model, In, Out, steps=400, lr=0.05,
                         var_weight=0.2, verbose=False)

        Y_before, _, _ = model(In)
        rmse_before = float(np.sqrt(np.mean((Out - Y_before.numpy()) ** 2)))

        rmse_after = refit_amplitudes(model, In, Out)

        assert rmse_after <= rmse_before + 1e-6

    def test_trained_amplitudes_approach_lstsq_solution(self):
        """With loss_type='rmse', training should converge toward the solve.

        A weak check (gradient descent is not run to full convergence and
        the model is float32) but it catches sign errors and column
        misalignment in the design matrix.
        """
        In, Out = _scaled_data()
        model = EBFModel(n_dims=2, n_nodes=6, seed=7)
        ebf.train._train(model, In, Out, steps=3000, lr=0.05,
                         var_weight=0.0, verbose=False)

        Y_trained, _, _ = model(In)
        coef, _rmse = solve_linear_block(model, In, Out)
        D = design_matrix(model, In)
        Y_solved = D @ np.concatenate([coef['a1'], coef['b1'], coef['b2']])

        # Predictions agree far more tightly than the raw coefficients,
        # which are near-degenerate for growing bases.
        assert np.corrcoef(Y_trained.numpy(), Y_solved)[0, 1] > 0.99

    def test_ridge_shrinks_coefficients(self):
        In, Out = _scaled_data()
        model = EBFModel(n_dims=2, n_nodes=8, seed=11)

        plain, _ = solve_linear_block(model, In, Out, ridge=0.0)
        heavy, _ = solve_linear_block(model, In, Out, ridge=10.0)

        assert np.linalg.norm(heavy['a1']) < np.linalg.norm(plain['a1'])

    def test_ridge_rmse_excludes_penalty_rows(self):
        """Reported RMSE must be measured on data rows only."""
        In, Out = _scaled_data()
        model = EBFModel(n_dims=2, n_nodes=6, seed=13)

        coef, rmse = solve_linear_block(model, In, Out, ridge=1.0)
        D = design_matrix(model, In)
        c = np.concatenate([coef['a1'], coef['b1'], coef['b2']])
        manual = float(np.sqrt(np.mean((D @ c - Out) ** 2)))

        assert rmse == pytest.approx(manual, rel=1e-6)


# ------------------------------------------------------------------
# Node subsetting
# ------------------------------------------------------------------

class TestKeepSubset:
    def test_keep_reduces_columns(self):
        In, _Out = _scaled_data()
        model = EBFModel(n_dims=2, n_nodes=8, seed=2)
        D = design_matrix(model, In, keep=[0, 2, 4])
        assert D.shape == (In.shape[0], 3 + 2 + 1)

    def test_dropping_a_node_cannot_improve_fit(self):
        In, Out = _scaled_data()
        model = EBFModel(n_dims=2, n_nodes=8, seed=2)

        _c, rmse_full = solve_linear_block(model, In, Out)
        _c, rmse_less = solve_linear_block(model, In, Out,
                                           keep=[0, 1, 2, 3, 4, 5, 6])
        assert rmse_less >= rmse_full - 1e-9

    def test_include_bias_false_preserves_trend_terms(self):
        In, Out = _scaled_data()
        model = EBFModel(n_dims=2, n_nodes=5, seed=4)
        coef, _rmse = solve_linear_block(model, In, Out, include_bias=False)

        np.testing.assert_allclose(coef['b1'], model.b1.numpy(), rtol=1e-6)
        np.testing.assert_allclose(coef['b2'], model.b2.numpy(), rtol=1e-6)
        assert coef['a1'].shape == (5,)


# ------------------------------------------------------------------
# assign / refit round trip
# ------------------------------------------------------------------

class TestAssign:
    def test_assign_round_trip(self):
        In, Out = _scaled_data()
        model = EBFModel(n_dims=2, n_nodes=6, seed=8)

        coef, rmse = solve_linear_block(model, In, Out)
        assign_linear_block(model, coef)

        Y, _, _ = model(In)
        actual = float(np.sqrt(np.mean((Out - Y.numpy()) ** 2)))
        assert actual == pytest.approx(rmse, rel=1e-4, abs=1e-5)

    def test_assign_length_mismatch_raises(self):
        In, Out = _scaled_data()
        model = EBFModel(n_dims=2, n_nodes=6, seed=8)
        coef, _ = solve_linear_block(model, In, Out, keep=[0, 1, 2])
        with pytest.raises(ValueError, match="3 entries"):
            assign_linear_block(model, coef)


# ------------------------------------------------------------------
# Node importance
# ------------------------------------------------------------------

class TestNodeImportance:
    def test_importance_non_negative(self):
        In, Out = _scaled_data()
        model = EBFModel(n_dims=2, n_nodes=7, seed=9)
        imp, _rmse = node_importance(model, In, Out)

        assert imp.shape == (7,)
        assert np.all(imp >= -1e-9)

    def test_importance_matches_manual_loo(self):
        In, Out = _scaled_data()
        model = EBFModel(n_dims=2, n_nodes=5, seed=10)
        imp, rmse_full = node_importance(model, In, Out)

        keep = [0, 1, 3, 4]
        _c, rmse_without_2 = solve_linear_block(model, In, Out, keep=keep)
        assert imp[2] == pytest.approx(rmse_without_2 - rmse_full, rel=1e-6)

    def test_duplicate_node_has_near_zero_importance(self):
        """A node co-located with another is redundant after refit."""
        In, Out = _scaled_data()
        model = EBFModel(n_dims=2, n_nodes=5, seed=12)

        nodes = model.Nodes.numpy()
        nodes[4] = nodes[3]
        model.Nodes.assign(nodes)
        ell = model.EllipsoidWeights.numpy()
        ell[4] = ell[3]
        model.EllipsoidWeights.assign(ell)

        imp, _ = node_importance(model, In, Out, ridge=1e-10)
        assert imp[3] < 1e-6 and imp[4] < 1e-6


# ------------------------------------------------------------------
# Public API surface
# ------------------------------------------------------------------

class TestPublicAPI:
    def test_get_node_importance_before_fit_raises(self):
        m = ebf.EBF(n_nodes=4)
        with pytest.raises(RuntimeError, match="not been fitted"):
            m.get_node_importance(np.zeros((5, 2)), np.zeros(5))

    def test_get_node_importance_shape_and_units(self):
        rng = np.random.default_rng(1)
        X = rng.normal(size=(60, 2))
        y = np.sin(X[:, 0]) + 0.5 * X[:, 1] ** 2

        m = ebf.EBF(n_nodes=5).fit(X, y, steps=300, verbose=False, seed=1)
        imp = m.get_node_importance(X, y)

        assert imp.shape == (5,)
        assert np.all(imp >= -1e-9)
        # Original output units, so comparable to the spread of y
        assert imp.max() < 10 * np.std(y)

    def test_get_node_importance_combined_array(self):
        rng = np.random.default_rng(2)
        X = rng.normal(size=(60, 2))
        y = np.sin(X[:, 0])
        m = ebf.EBF(n_nodes=4).fit(X, y, steps=200, verbose=False, seed=1)

        separate = m.get_node_importance(X, y)
        combined = m.get_node_importance(np.column_stack([X, y]))
        np.testing.assert_allclose(separate, combined, rtol=1e-6)

    def test_get_node_importance_dim_mismatch_raises(self):
        rng = np.random.default_rng(3)
        X = rng.normal(size=(60, 2))
        y = np.sin(X[:, 0])
        m = ebf.EBF(n_nodes=4).fit(X, y, steps=100, verbose=False, seed=1)

        with pytest.raises(ValueError, match="input dimensions"):
            m.get_node_importance(rng.normal(size=(10, 3)), np.zeros(10))
