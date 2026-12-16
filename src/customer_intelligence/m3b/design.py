"""Sparse design-matrix construction for nested discrete-time logistic models."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy import sparse

from customer_intelligence.m3a.outcomes import prediction_day_grid
from customer_intelligence.m3b.preprocess import StaticPreprocessor


ModelSpec = Literal["temporal", "full"]


@dataclass
class DesignBundle:
    X: sparse.csr_matrix
    y: np.ndarray | None
    feature_names: list[str]
    msno: np.ndarray
    residual_day: np.ndarray
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class LandmarkDesignFactory:
    """Fit preprocessing on train customers; build temporal/full person-period matrices."""

    residual_max_day: int
    landmark_days: int
    numeric_cols: list[str]
    boolean_cols: list[str]
    categorical_cols: list[str]
    full_additional_cols: list[str]
    drop_day_reference: int = 0
    preprocessor: StaticPreprocessor | None = None
    r_mean_: float = 0.0
    r_scale_: float = 1.0
    feature_names_temporal_: list[str] = field(default_factory=list)
    feature_names_full_: list[str] = field(default_factory=list)

    def fit(self, train_customers: pd.DataFrame) -> LandmarkDesignFactory:
        # Static block uses full-additional columns only; r is in the temporal block.
        static_numeric = [
            c
            for c in self.full_additional_cols
            if c in self.numeric_cols and c in train_customers.columns
        ]
        static_bool = [
            c
            for c in self.full_additional_cols
            if c in self.boolean_cols and c in train_customers.columns
        ]
        static_cat = [
            c
            for c in self.full_additional_cols
            if c in self.categorical_cols and c in train_customers.columns
        ]
        self.preprocessor = StaticPreprocessor(
            numeric_cols=static_numeric,
            boolean_cols=static_bool,
            categorical_cols=static_cat,
        )
        self.preprocessor.fit(train_customers)

        r = pd.to_numeric(train_customers["remaining_entitlement_days"], errors="coerce")
        r_filled = r.fillna(r.median() if r.notna().any() else 0.0).to_numpy(dtype=float)
        self.r_mean_ = float(r_filled.mean())
        self.r_scale_ = float(r_filled.std(ddof=0)) or 1.0

        # Discover feature names via a tiny transform
        probe_days = np.array([0, 1, self.residual_max_day], dtype=int)
        probe_r = np.array([0.0, 1.0, np.nan], dtype=float)
        Xt, names_t = self._temporal_matrix(probe_days, probe_r)
        self.feature_names_temporal_ = names_t
        Xs = self.preprocessor.transform(train_customers.iloc[:3])
        self.feature_names_full_ = names_t + list(self.preprocessor.feature_names_)
        del Xt, Xs
        return self

    def _temporal_matrix(
        self, residual_day: np.ndarray, remaining_entitlement_days: np.ndarray
    ) -> tuple[sparse.csr_matrix, list[str]]:
        n = len(residual_day)
        d = np.asarray(residual_day, dtype=int)
        r_raw = np.asarray(remaining_entitlement_days, dtype=float)
        r_known = (~np.isnan(r_raw)).astype(float)
        r_filled = np.where(np.isnan(r_raw), self.r_mean_, r_raw)
        r_scaled = (r_filled - self.r_mean_) / self.r_scale_

        day_lt = np.zeros(n, dtype=float)
        day_eq = np.zeros(n, dtype=float)
        day_gt = np.zeros(n, dtype=float)
        known = r_known.astype(bool)
        day_lt[known] = (d[known] < r_filled[known]).astype(float)
        day_eq[known] = (d[known] == r_filled[known]).astype(float)
        day_gt[known] = (d[known] > r_filled[known]).astype(float)

        day_levels = [
            j for j in range(0, self.residual_max_day + 1) if j != self.drop_day_reference
        ]
        # Map residual day -> column index; reference day excluded (all-zero row).
        map_col = np.full(self.residual_max_day + 1, -1, dtype=int)
        for j, lvl in enumerate(day_levels):
            map_col[lvl] = j
        col_ids = map_col[d]
        mask = col_ids >= 0
        rows = np.nonzero(mask)[0]
        cols = col_ids[mask]
        data = np.ones(rows.shape[0], dtype=float)
        day_mat = sparse.csr_matrix(
            (data, (rows, cols)), shape=(n, len(day_levels)), dtype=float
        )
        names = [f"residual_day__{lvl}" for lvl in day_levels]
        extra = np.column_stack([r_known, r_scaled, day_lt, day_eq, day_gt])
        extra_names = [
            "r_known",
            "remaining_entitlement_days",
            "day_before_entitlement_end",
            "day_equals_entitlement_end",
            "day_after_entitlement_end",
        ]
        X = sparse.hstack([day_mat, sparse.csr_matrix(extra)], format="csr")
        return X, names + extra_names

    def build_training(
        self, customers: pd.DataFrame, *, spec: ModelSpec
    ) -> DesignBundle:
        assert self.preprocessor is not None
        usable = customers.loc[customers["outcome_usable"]].reset_index(drop=True)
        durs = usable["residual_duration_days"].to_numpy(dtype=int)
        evs = usable["event_indicator"].to_numpy(dtype=int)
        n_per = durs + 1
        n_rows = int(n_per.sum())
        d = np.empty(n_rows, dtype=int)
        y = np.zeros(n_rows, dtype=int)
        cust_idx = np.empty(n_rows, dtype=int)
        starts = np.cumsum(n_per) - n_per
        for i, (dur, ev, start) in enumerate(zip(durs, evs, starts)):
            end = start + dur + 1
            d[start:end] = np.arange(0, dur + 1, dtype=int)
            cust_idx[start:end] = i
            if ev == 1:
                y[start + dur] = 1
        rem = usable["remaining_entitlement_days"].to_numpy(dtype=float)
        r = rem[cust_idx]
        msno = usable["msno"].astype(str).to_numpy()[cust_idx]

        Xt, names_t = self._temporal_matrix(d, r)
        if spec == "temporal":
            return DesignBundle(
                X=Xt,
                y=y,
                feature_names=names_t,
                msno=msno,
                residual_day=d,
                meta={"n_customers": int(len(usable)), "spec": spec},
            )

        static = self.preprocessor.transform(usable)
        X = sparse.hstack([Xt, static[cust_idx]], format="csr")
        names = names_t + list(self.preprocessor.feature_names_)
        return DesignBundle(
            X=X,
            y=y,
            feature_names=names,
            msno=msno,
            residual_day=d,
            meta={"n_customers": int(len(usable)), "spec": spec},
        )

    def build_prediction_batch(
        self,
        customers: pd.DataFrame,
        *,
        spec: ModelSpec,
    ) -> DesignBundle:
        """Full residual grids for a customer batch (outcomes unused)."""
        assert self.preprocessor is not None
        grid = prediction_day_grid(self.residual_max_day)
        n_c = len(customers)
        d = np.tile(np.asarray(grid, dtype=int), n_c)
        msno = np.repeat(customers["msno"].astype(str).to_numpy(), len(grid))
        rem = customers["remaining_entitlement_days"].to_numpy()
        r = np.repeat(
            np.asarray(
                [
                    float("nan") if (x is None or (isinstance(x, float) and np.isnan(x))) else float(x)
                    for x in rem
                ],
                dtype=float,
            ),
            len(grid),
        )
        Xt, names_t = self._temporal_matrix(d, r)
        if spec == "temporal":
            return DesignBundle(
                X=Xt,
                y=None,
                feature_names=names_t,
                msno=msno,
                residual_day=d,
                meta={"n_customers": n_c, "spec": spec, "grid_len": len(grid)},
            )
        static = self.preprocessor.transform(customers)
        idx = np.repeat(np.arange(n_c, dtype=int), len(grid))
        X = sparse.hstack([Xt, static[idx]], format="csr")
        names = names_t + list(self.preprocessor.feature_names_)
        return DesignBundle(
            X=X,
            y=None,
            feature_names=names,
            msno=msno,
            residual_day=d,
            meta={"n_customers": n_c, "spec": spec, "grid_len": len(grid)},
        )
