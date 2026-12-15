"""Validate on past campaigns, train on all of them, and write the 24/25 submission.

Usage:  python scripts/train.py
Outputs: reports/cv_results.md, reports/feature_importance.csv, submissions/submission.csv
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore", category=UserWarning)

from citrus import config, models, pipeline  # noqa: E402


def main() -> None:
    f_train, f_test = pipeline.prepare()

    candidates = {
        "LightGBM, Tweedie loss": lambda: models.Model("tweedie", {"tweedie_variance_power": 1.5}),
        "LightGBM, log target": lambda: models.Model("log"),
        "Ensemble (Tweedie + log, 50/50)": models.Ensemble,
    }
    rows = []
    for valid_c, _ in models.FOLDS:
        va = f_train[f_train["campaign"] == valid_c]
        for name, pred in models.baselines(va).items():
            rows.append({"model": f"Baseline: {name}", "valid": valid_c, **models.score(va[config.TARGET].to_numpy(), pred)})
    for name, make in candidates.items():
        for r in models.cross_validate(f_train, make).to_dict("records"):
            rows.append({"model": name, **r})
    res = pd.DataFrame(rows)
    table = res.pivot_table(index="model", columns="valid", values="r2", sort=False)
    table["mean R2"] = table.mean(axis=1)

    config.REPORTS_DIR.mkdir(exist_ok=True)
    with open(config.REPORTS_DIR / "cv_results.md", "w", encoding="utf-8") as f:
        f.write("# Time-based validation (R² on tonnage per plot-month)\n\n")
        f.write("Each column trains on all earlier campaigns and predicts the named one.\n\n")
        f.write(table.round(3).to_markdown() + "\n")
    print(table.round(3))

    final = models.Ensemble().fit(f_train)
    final.importance().rename("gain_share").to_csv(config.REPORTS_DIR / "feature_importance.csv")

    config.SUBMISSIONS_DIR.mkdir(exist_ok=True)
    sub = pd.DataFrame({"id": f_test["id"].astype(int), config.TARGET: final.predict(f_test)})
    assert len(sub) == 411 and sub[config.TARGET].notna().all() and (sub[config.TARGET] >= 0).all()
    sub.sort_values("id").to_csv(config.SUBMISSIONS_DIR / "submission.csv", index=False)
    print(f"submission written: {len(sub)} rows, total {sub[config.TARGET].sum():,.0f} kg")


if __name__ == "__main__":
    np.random.seed(config.SEED)
    main()
