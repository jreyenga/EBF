# -*- coding: utf-8 -*-
"""
Closed-form least-squares solve for the linear block of an EBF model.

With node positions and ellipsoid matrices held fixed, the EBF forward pass

    Y = sum_j [ a1_j * phi(r2_j(x)) ] + x.b1 + b2

is **linear** in ``a1``, ``b1`` and ``b2``.  Freezing ``Nodes`` and
``EllipsoidWeights`` freezes every ``r2_j(x)``, so ``phi(r2_j(x))`` becomes a
constant feature matrix ``Phi`` of shape ``(n_points, n_nodes)`` and the model
reduces to an ordinary least-squares problem::

    Y = [Phi | X | 1] @ [a1; b1; b2]

This module provides that solve.  It underpins three things:

1. **Truncation repair** — drop any subset of nodes, re-solve, and you have the
   exact best model on the survivors, with no gradient descent.
2. **Node importance** — leave-one-node-out *with refit* is one solve per node
   rather than a retrain.  This is the only correct way to measure importance
   for growing bases, where naively zeroing one node of a cancelling pair is
   catastrophic while refitting absorbs it.
3. **Cascade construction** — the amplitudes come free at every stage.

The third is groundwork for adaptive node-count selection and has no consumer
in the library yet; the first two back :meth:`ebf.EBF.get_node_importance` and
``examples/node_count_gallery.py``.

All functions operate on **scaled** (standardized) data, matching
``ebf.model`` and ``ebf.train``.

Basis contract
--------------
:func:`basis_columns` assumes every registered basis function has the form

    ``fn(r2, a1, eps) -> reduce_sum(a1 * g(r2), axis=1)``

with ``g`` elementwise in ``r2``.  Every function in ``BASIS_FUNCTIONS``
satisfies this, and ``tests/test_linear_solve.py`` asserts it for all of them.
Pass ``verify=True`` to check a custom basis at runtime.

Numerical note
--------------
For *growing* bases (``multiquadric``, ``cubic``, ``thin_plate``, ...) the
columns of ``Phi`` are strongly correlated by construction — the same
cancellation that lets those bases represent local features makes the system
ill-conditioned.  The solve therefore runs in float64 via
``numpy.linalg.lstsq`` with an explicit ``rcond``, never the normal equations.
"""
import numpy as np
import tensorflow as tf

from ebf.model import DeltaAll, NonEuclidDistance

# Relative singular-value cutoff for lstsq.  The design matrix is built from
# float32 model weights (~1e-7 relative precision), so cutting below ~1e-8
# would fit numerical noise in the near-collinear directions that growing
# bases produce.
DEFAULT_RCOND = 1e-8


def basis_columns(model, X, verify=False):
    """Per-node basis feature matrix ``Phi`` at the given points.

    ``Phi[i, j]`` is node *j*'s basis value at point *i*, **excluding** its
    amplitude ``a1_j`` — that is, ``model(X)`` reconstructs as
    ``Phi @ a1 + X @ b1 + b2``.

    Parameters
    ----------
    model : EBFModel
        Model supplying ``Nodes``, ``EllipsoidWeights`` and the basis.
    X : array-like, shape (n_points, n_dims)
        Points in **scaled** space.
    verify : bool, optional
        Check the linearity contract by comparing ``Phi @ a1`` against a
        direct call to the basis function.  Default ``False``; use for
        custom bases registered outside ``BASIS_FUNCTIONS``.

    Returns
    -------
    Phi : numpy.ndarray, shape (n_points, n_nodes), float64

    Raises
    ------
    NotImplementedError
        If the basis takes more than one per-node weight (``n_params > 1``).
        Such a basis is not linear in a single amplitude vector, so the
        closed-form solve does not apply.
    """
    if model._n_params != 1:
        raise NotImplementedError(
            f"basis '{model.basis}' uses n_params={model._n_params}; the "
            "closed-form linear solve requires a basis linear in a single "
            "per-node amplitude (n_params=1).")

    X = tf.cast(X, tf.float32)
    deltas = DeltaAll(X, model.Nodes)                       # (n_points, n_nodes, n_dims)
    r2 = NonEuclidDistance(deltas, model.EllipsoidWeights,
                           model.n_dims)                    # (n_points, n_nodes)

    # Evaluate g(r2) elementwise.  Every registered basis reduces over axis 1
    # after scaling by a1, so flattening to a single column and passing
    # a1 = [1.0] makes that reduction a no-op and returns g itself.
    flat = tf.reshape(r2, [-1, 1])                          # (n_points*n_nodes, 1)
    unit = tf.ones([1], dtype=tf.float32)
    Phi = tf.reshape(model._fn(flat, unit, model.eps), tf.shape(r2))

    Phi = Phi.numpy().astype(np.float64)

    if verify:
        direct = model._fn(r2, model.a1, model.eps).numpy()
        recon = Phi @ model.a1.numpy().astype(np.float64)
        if not np.allclose(recon, direct, rtol=1e-4, atol=1e-5):
            raise ValueError(
                f"basis '{model.basis}' violates the linearity contract: "
                "Phi @ a1 does not reproduce fn(r2, a1). The closed-form "
                "solve is not valid for this basis.")

    return Phi


def design_matrix(model, X, keep=None, include_bias=True):
    """Full least-squares design matrix ``[Phi | X | 1]``.

    Parameters
    ----------
    model : EBFModel
    X : array-like, shape (n_points, n_dims)
        Points in scaled space.
    keep : array-like of int or bool, or None, optional
        Node subset to retain.  ``None`` (default) keeps all nodes.
        Used for truncation and leave-one-node-out.
    include_bias : bool, optional
        Include the linear trend columns ``X`` and the constant column
        (ADR-004).  Default ``True``.

    Returns
    -------
    D : numpy.ndarray, shape (n_points, n_kept [+ n_dims + 1]), float64
    """
    Phi = basis_columns(model, X)
    if keep is not None:
        Phi = Phi[:, np.asarray(keep)]
    if not include_bias:
        return Phi

    X64 = np.asarray(X, dtype=np.float64)
    ones = np.ones((X64.shape[0], 1), dtype=np.float64)
    return np.hstack([Phi, X64, ones])


def _lstsq(D, Y, ridge, rcond):
    """Least-squares solve of ``D @ c = Y`` with optional row-augmented ridge.

    Returns the coefficients and the RMSE on the **data** rows only — the
    ridge rows are a penalty, not observations, and including them would
    inflate the reported error.
    """
    if ridge > 0.0:
        n_coef = D.shape[1]
        D_aug = np.vstack([D, np.sqrt(ridge) * np.eye(n_coef)])
        Y_aug = np.concatenate([Y, np.zeros(n_coef)])
    else:
        D_aug, Y_aug = D, Y

    c, *_ = np.linalg.lstsq(D_aug, Y_aug, rcond=rcond)
    resid = D @ c - Y
    return c, float(np.sqrt(np.mean(resid ** 2)))


def solve_linear_block(model, X, Y, keep=None, ridge=0.0,
                       rcond=DEFAULT_RCOND, include_bias=True):
    """Least-squares solve for ``a1`` (and optionally ``b1``, ``b2``).

    Minimizes ``||[Phi | X | 1] @ c - Y||^2`` over the linear block, holding
    node positions and ellipsoids fixed.  This is the global optimum of the
    RMSE data term for the given node geometry — the ADR-002 and ADR-011
    regularizers do not depend on ``a1``, ``b1`` or ``b2``, so they do not
    enter the solve.

    Parameters
    ----------
    model : EBFModel
    X : array-like, shape (n_points, n_dims)
        Scaled input points.
    Y : array-like, shape (n_points,)
        Scaled output values.
    keep : array-like or None, optional
        Node subset to solve over.  ``None`` keeps all nodes.
    ridge : float, optional
        Tikhonov penalty on the coefficients, applied by row augmentation
        (more stable than the normal equations).  Default ``0.0``.
        The bias columns are penalized too when *include_bias* is True;
        for a heavily regularized fit prefer solving the bias separately.
    rcond : float, optional
        Relative singular-value cutoff.  Default :data:`DEFAULT_RCOND`.
    include_bias : bool, optional
        Solve for the linear trend terms as well.  Default ``True``.

    Returns
    -------
    coef : dict
        ``{'a1': (n_kept,), 'b1': (n_dims,), 'b2': (1,)}`` — ``b1``/``b2``
        are the model's current values when *include_bias* is False.
    rmse : float
        Root mean squared residual of the solution, in scaled units.
    """
    Y64 = np.asarray(Y, dtype=np.float64).ravel()
    D = design_matrix(model, X, keep=keep, include_bias=include_bias)
    c, rmse = _lstsq(D, Y64, ridge, rcond)
    return _unpack(model, c, include_bias), rmse


def _unpack(model, c, include_bias):
    """Split a solved coefficient vector into the model's parameter groups."""
    if not include_bias:
        return {'a1': c,
                'b1': model.b1.numpy().astype(np.float64),
                'b2': model.b2.numpy().astype(np.float64)}
    n_kept = c.shape[0] - (model.n_dims + 1)
    return {'a1': c[:n_kept],
            'b1': c[n_kept:n_kept + model.n_dims],
            'b2': c[n_kept + model.n_dims:]}


def assign_linear_block(model, coef):
    """Write a solved linear block back into the model's variables.

    Parameters
    ----------
    model : EBFModel
        Modified in place.  ``coef['a1']`` must match ``model.n_nodes``.
    coef : dict
        As returned by :func:`solve_linear_block`.
    """
    a1 = np.asarray(coef['a1'], dtype=np.float32)
    if a1.shape[0] != model.n_nodes:
        raise ValueError(
            f"coef['a1'] has {a1.shape[0]} entries but the model has "
            f"{model.n_nodes} nodes. Build a smaller model first, or pass "
            "the full-length vector.")
    model.a1.assign(a1)
    model.b1.assign(np.asarray(coef['b1'], dtype=np.float32))
    model.b2.assign(np.asarray(coef['b2'], dtype=np.float32).reshape(1))


def refit_amplitudes(model, X, Y, **kwargs):
    """Solve the linear block and write it back into *model*.

    Convenience wrapper over :func:`solve_linear_block` +
    :func:`assign_linear_block`.  Because the solve is the global optimum of
    the RMSE data term for the current node geometry, the resulting training
    RMSE is **guaranteed not to be worse** than the model's current one.

    Returns
    -------
    rmse : float
        Root mean squared residual after the refit, in scaled units.
    """
    coef, rmse = solve_linear_block(model, X, Y, **kwargs)
    assign_linear_block(model, coef)
    return rmse


def node_importance(model, X, Y, ridge=0.0, rcond=DEFAULT_RCOND):
    """Leave-one-node-out importance, **with amplitude refit**.

    For each node *j*, drops it from the design matrix, re-solves the linear
    block over the survivors, and reports how much the RMSE degrades.  The
    refit is what makes this meaningful: for growing bases, node
    contributions cancel against one another, so simply zeroing a node's
    amplitude overstates its importance enormously — the survivors can absorb
    most of its job if allowed to re-solve.

    Parameters
    ----------
    model : EBFModel
    X : array-like, shape (n_points, n_dims)
        Scaled input points.  May be held-out data.
    Y : array-like, shape (n_points,)
        Scaled output values.
    ridge, rcond : see :func:`solve_linear_block`.

    Returns
    -------
    importance : numpy.ndarray, shape (n_nodes,)
        ``rmse_without_j - rmse_full``, in scaled units.  Non-negative up to
        solver tolerance — dropping a column cannot improve a least-squares
        fit.  Larger means the node is doing more irreplaceable work.
    rmse_full : float
        Baseline RMSE with all nodes, in scaled units.
    """
    # The forward pass is the expensive part — build the design matrix once
    # and drop columns from it, rather than re-evaluating the basis per node.
    Y64 = np.asarray(Y, dtype=np.float64).ravel()
    D = design_matrix(model, X)
    _c, rmse_full = _lstsq(D, Y64, ridge, rcond)

    n = model.n_nodes
    importance = np.empty(n, dtype=np.float64)
    for j in range(n):
        _cj, rmse_j = _lstsq(np.delete(D, j, axis=1), Y64, ridge, rcond)
        importance[j] = rmse_j - rmse_full

    return importance, rmse_full
