# Time-based validation (R² on tonnage per plot-month)

Each column trains on all earlier campaigns and predicts the named one.

| model                                           |   22/23 |   23/24 |   mean R2 |
|:------------------------------------------------|--------:|--------:|----------:|
| Baseline: same month last campaign              |  -0.003 |  -0.235 |    -0.119 |
| Baseline: history yield x surface x month share |   0.42  |   0.009 |     0.215 |
| LightGBM, Tweedie loss                          |   0.438 |   0.4   |     0.419 |
| LightGBM, log target                            |   0.334 |   0.384 |     0.359 |
| Ensemble (Tweedie + log, 50/50)                 |   0.412 |   0.411 |     0.411 |
