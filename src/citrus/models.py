"""Models and time-based validation."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score

from . import config
from .features import CATEGORICAL, NUMERIC

# Validate as the competition is scored: train on past campaigns, predict the next one.
FOLDS = [("22/23", ["20/21", "21/22"]), ("23/24", ["20/21", "21/22", "22/23"])]

LGB_PARAMS = dict(
    n_estimators=600, learning_rate=0.03, num_leaves=15, min_child_samples=20,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
    random_state=config.SEED, verbose=-1,
)


def _matrix(df: pd.DataFrame, categories: dict | None = None) -> tuple[pd.DataFrame, dict]:
    X = df[CATEGORICAL + NUMERIC].copy()
    categories = categories or {c: sorted(X[c].dropna().astype(str).unique()) for c in CATEGORICAL}
    for c in CATEGORICAL:
        X[c] = pd.Categorical(X[c].astype(str), categories=categories[c])
    X["uprooted"] = X["uprooted"].astype(float)
    return X, categories


class Model:
    """LightGBM with a selectable target formulation.

    - 'log': fit log1p(tonnage), predict expm1 with a smearing correction for the bias of the
      back-transform (estimated on the training residuals, not on the leaderboard);
    - 'tweedie': fit raw tonnage with a Tweedie loss, suited to skewed positive targets;
    - 'l2': fit raw tonnage with squared error, which is what R^2 rewards.
    """

    def __init__(self, target: str = "tweedie", params: dict | None = None):
        self.target = target
        base = {**LGB_PARAMS}
        if target == "tweedie":
            base.update(objective="tweedie", tweedie_variance_power=1.3)
        self.params = {**base, **(params or {})}

    def fit(self, df: pd.DataFrame) -> "Model":
        X, self.categories = _matrix(df)
        y = df[config.TARGET].to_numpy()
        self.model = lgb.LGBMRegressor(**self.params)
        if self.target == "log":
            self.model.fit(X, np.log1p(y))
            resid = np.log1p(y) - self.model.predict(X)
            self.smearing = float(np.mean(np.exp(resid)))
        else:
            self.model.fit(X, y)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X, _ = _matrix(df, self.categories)
        p = self.model.predict(X)
        if self.target == "log":
            p = np.expm1(p) * self.smearing
        return np.clip(p, 0, None)

    def importance(self) -> pd.Series:
        imp = self.model.booster_.feature_importance(importance_type="gain")
        return pd.Series(imp, index=self.model.booster_.feature_name()).sort_values(ascending=False)


def baselines(valid: pd.DataFrame) -> dict[str, np.ndarray]:
    """Simple references any model must beat."""
    last = valid["prev_month_tonnage"].fillna(valid["prev_total_per_month"])
    return {
        "same month last campaign": last.fillna(0).to_numpy(),
        "history yield x surface x month share": valid["expected_from_history"].fillna(last).fillna(0).to_numpy(),
    }


def score(y: np.ndarray, p: np.ndarray) -> dict:
    return {"r2": r2_score(y, p), "mae": mean_absolute_error(y, p)}


def cross_validate(features: pd.DataFrame, make_model) -> pd.DataFrame:
    rows = []
    for valid_c, train_cs in FOLDS:
        tr = features[features["campaign"].isin(train_cs)]
        va = features[features["campaign"] == valid_c]
        model = make_model().fit(tr)
        rows.append({"valid": valid_c, **score(va[config.TARGET].to_numpy(), model.predict(va))})
    return pd.DataFrame(rows)



class Ensemble:
    """Equal-weight average of a Tweedie model and a log-target model.

    The two losses err in opposite directions on large harvests (Tweedie tends to over-shoot,
    the log model to under-shoot), so averaging them is more stable across campaigns. Weights
    are fixed at 50/50: they are not tuned, neither on validation nor on the leaderboard.
    """

    def __init__(self):
        self.members = [Model("tweedie", {"tweedie_variance_power": 1.5}), Model("log")]

    def fit(self, df):
        for m in self.members:
            m.fit(df)
        return self

    def predict(self, df):
        return np.mean([m.predict(df) for m in self.members], axis=0)

    def importance(self) -> pd.Series:
        imp = pd.concat([m.importance() / m.importance().sum() for m in self.members], axis=1).mean(axis=1)
        return imp.sort_values(ascending=False)
