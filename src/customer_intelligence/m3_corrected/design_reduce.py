"""Reduced parameterization that preserves the original L2-penalized objective."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import sparse


@dataclass
class ReducedDesign:
    """Optimize on X_red; map coefficients back to the original feature space.

    Allowed reductions (documented):
    - Drop all-ones columns such as training ``r_known`` (optimum coef must be 0
      with an unpenalized intercept; unknown-r rows still get coef 0 on reload).
    - Drop all-zero columns (missingness indicators unused in train).

    Entitlement before/equals/after indicators are retained (dropping one would
    change the L2 geometry).
    """

    X_full: sparse.csr_matrix
    X_red: sparse.csr_matrix
    y: np.ndarray
    feature_names_full: list[str]
    feature_names_red: list[str]
    keep_indices: list[int]
    dropped: list[dict[str, Any]]

    def expand_coef(self, w_red: np.ndarray) -> np.ndarray:
        w = np.zeros(len(self.feature_names_full), dtype=float)
        w[np.asarray(self.keep_indices, dtype=int)] = np.asarray(w_red, dtype=float).ravel()
        return w

    def reduce_coef(self, w_full: np.ndarray) -> np.ndarray:
        return np.asarray(w_full, dtype=float).ravel()[np.asarray(self.keep_indices, dtype=int)]


def reduce_design(
    X: sparse.spmatrix,
    y: np.ndarray,
    feature_names: list[str],
    *,
    drop_all_ones: bool = True,
    drop_all_zeros: bool = True,
) -> ReducedDesign:
    X = sparse.csr_matrix(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n, p = X.shape
    assert len(feature_names) == p
    keep: list[int] = []
    dropped: list[dict[str, Any]] = []
    for j, name in enumerate(feature_names):
        col = X.getcol(j)
        nnz = int(col.nnz)
        if drop_all_zeros and nnz == 0:
            dropped.append({"index": j, "name": name, "reason": "all_zero"})
            continue
        if drop_all_ones and nnz == n and np.allclose(col.data, 1.0):
            dropped.append({"index": j, "name": name, "reason": "all_ones"})
            continue
        # also catch dense constant ones stored sparsely incorrectly
        if drop_all_ones and nnz == n:
            data = col.data
            if data.min() == data.max() == 1.0:
                dropped.append({"index": j, "name": name, "reason": "all_ones"})
                continue
        keep.append(j)
    # Empty keep is valid (intercept-only); map all dropped coefs to 0.
    X_red = X[:, keep] if keep else sparse.csr_matrix((n, 0), dtype=np.float64)
    names_red = [feature_names[j] for j in keep]
    return ReducedDesign(
        X_full=X,
        X_red=X_red.tocsr(),
        y=y,
        feature_names_full=list(feature_names),
        feature_names_red=names_red,
        keep_indices=keep,
        dropped=dropped,
    )
