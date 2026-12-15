# Citrus yield prediction

> Predict the tonnage of citrus harvested per plot, variety and month for the 2024/25 season,
> from four seasons of production history and the plots' agronomic data.
> Kaggle community competition *« Prédiction de production des agrumes 2025 »*
> (Dec 2025 – Jan 2026, 107 participants, 59 teams), entered solo: **final rank 4th**.

This repository is a clean, reproducible rebuild of my approach, written after the competition.
It fixes the weaknesses of my competition code: leaderboard-tuned calibration and blend weights,
and a validation scheme that did not reflect how the test set is built.

## The problem

Growers plan picking crews, packing and sales from an estimate of each orchard's harvest.
The task is to predict 411 plot × variety × month quantities for 2024/25, trained on
1,629 observations from 2020/21 to 2023/24. The metric is R² on tonnage, so large harvests
dominate the score.

## Data and cleaning

| Table | Content | Cleaning applied |
|---|---|---|
| Production (train/test) | Tonnage per plot, variety, month | Keyed on **site + plot + variety**: the traceability code groups several plots and is never used as a key |
| Plot register | Surface, planting date, rootstock, uprooting, per season | Surface = end-of-season surface, or start-of-season surface when the plot was uprooted; surfaces **summed** per plot |
| Irrigation (5 files) | Daily water per plot, Oct 2020 – Sep 2025 | The files are overlapping two-year exports: concatenated then deduplicated; one documented outlier corrected |
| N-P-K fertilisation | Dated nutrient inputs per plot | Negative nitrogen set to 0; four documented outliers corrected |
| Climate | Daily temperature, humidity, ET0 per weather station; monthly rainfall | Anonymised sites linked to stations through the organisers' own sheet, including their substitute station when a domain has no data |

## Approach

1. **Agronomic timing.** Fruit harvested in season Y/Y+1 flowers and grows from March to
   September of year Y. Irrigation, fertilisation and weather are therefore aggregated over that
   growth window, which is fully known before the harvest begins. Temperatures and humidity are
   averaged, rainfall, ET0 and irrigation are summed, and inputs are expressed per hectare.
2. **History without leakage.** Each row only sees production from strictly earlier seasons:
   previous total and yield per hectare, mean and maximum past yield, the plot's past monthly
   harvest calendar and the variety's calendar.
3. **Harvest calendar.** The test file tells which months each plot is harvested in; the number of
   harvest months and each month's position in the season are used as features.
4. **Models.** LightGBM with two losses suited to a skewed, positive target: a Tweedie loss on
   tonnage and a squared loss on log tonnage (with a smearing correction for the back-transform).
   The final model averages them 50/50. The weights are fixed, not tuned.
5. **Validation that mirrors the test.** Train on all earlier seasons, predict the next one:
   2022/23 from 2020/21–2021/22, then 2023/24 from 2020/21–2022/23.

## Results

Time-based validation, R² on tonnage per plot-month (`reports/cv_results.md`):

| Model | 2022/23 | 2023/24 | Mean |
|---|---|---|---|
| Baseline: same month, last season | −0.003 | −0.235 | −0.119 |
| Baseline: past yield × surface × month share | 0.420 | 0.009 | 0.215 |
| LightGBM, Tweedie loss | 0.438 | 0.400 | 0.419 |
| LightGBM, log target | 0.334 | 0.384 | 0.359 |
| **Ensemble (final)** | **0.412** | **0.411** | **0.411** |

The ensemble is the most stable across seasons, which is what matters for an unseen season.
These scores are not comparable with the leaderboard (different season, different rows).

**What drives the harvest** (`reports/feature_importance.csv`): plot surface, variety and site
first, then the plot's production history, its harvest calendar, orchard age, and growth-window
potassium, temperature and irrigation. In ablations, removing the weather features lowers mean
validation R² to 0.37, and removing irrigation and N-P-K lowers it to 0.33.

**What did not work:** a two-stage model (season total, then monthly split) scored lower
(R² between 0.15 and 0.37), and a squared loss on raw tonnage was unstable (negative R²).

## Lessons from the competition

- Calibrating predictions to a target mean and tuning blend weights on the public leaderboard
  gave quick gains that did not hold. Validation must imitate the test: a future season.
- Most of the work is in the data: keys, surfaces, overlapping files and agronomic timing
  mattered more than the choice of algorithm.

## Run it

```bash
pip install -r requirements.txt
# download the competition files into data/ (not versioned, subject to the competition rules)
python scripts/train.py      # validation report, feature importance, submission
python -m pytest tests       # campaign logic, no-leakage check, deduplication
```

```
src/citrus/   config.py · data.py (loading, cleaning) · features.py · models.py · pipeline.py
scripts/      train.py
tests/        test_pipeline.py
reports/      cv_results.md · feature_importance.csv
```

## Author

Ayman Knadel, final-year engineering student, EMINES – UM6P (Morocco).
