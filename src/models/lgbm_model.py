"""LightGBM panel regressor: predicts 5-day forward log return from cross-sectional features.

Interface (used by evaluate.py):
    fit(X_train: DataFrame, y_train: Series) -> self
    predict(X_test: DataFrame) -> np.ndarray
"""

from __future__ import annotations

import numpy as np
import pandas as pd

try:
    import lightgbm as lgb
except ImportError as e:
    raise SystemExit("lightgbm not installed. pip install lightgbm") from e


class LGBMModel:
    def __init__(self, **overrides):
        self.params = dict(
            objective="regression",
            metric="rmse",
            learning_rate=0.02,
            num_leaves=63,
            feature_fraction=0.8,
            bagging_fraction=0.8,
            bagging_freq=5,
            min_data_in_leaf=100,
            lambda_l2=1.0,
            verbose=-1,
        )
        self.params.update(overrides)
        self.num_boost_round = 800
        self.early_stopping_rounds = 50
        self.model: lgb.Booster | None = None
        self.feature_names: list[str] = []

    @staticmethod
    def _prep(X: pd.DataFrame) -> np.ndarray:
        return np.ascontiguousarray(X.to_numpy(dtype=np.float32))

    @staticmethod
    def _prep_y(y: pd.Series) -> np.ndarray:
        return np.ascontiguousarray(y.to_numpy(dtype=np.float32))

    def fit(self, X: pd.DataFrame, y: pd.Series, X_val: pd.DataFrame | None = None,
            y_val: pd.Series | None = None) -> "LGBMModel":
        self.feature_names = list(X.columns)
        train_set = lgb.Dataset(
            self._prep(X), label=self._prep_y(y), feature_name=self.feature_names,
        )
        valid_sets = [train_set]
        valid_names = ["train"]
        callbacks = [lgb.log_evaluation(0)]
        if X_val is not None and y_val is not None and len(X_val) > 0:
            val_set = lgb.Dataset(
                self._prep(X_val), label=self._prep_y(y_val),
                reference=train_set, feature_name=self.feature_names,
            )
            valid_sets.append(val_set)
            valid_names.append("val")
            callbacks.append(lgb.early_stopping(self.early_stopping_rounds, verbose=False))
        self.model = lgb.train(
            self.params,
            train_set,
            num_boost_round=self.num_boost_round,
            valid_sets=valid_sets,
            valid_names=valid_names,
            callbacks=callbacks,
        )
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model not fit yet.")
        return self.model.predict(self._prep(X))

    def feature_importance(self) -> pd.Series:
        if self.model is None:
            return pd.Series(dtype=float)
        return pd.Series(
            self.model.feature_importance(importance_type="gain"),
            index=self.feature_names,
        ).sort_values(ascending=False)
