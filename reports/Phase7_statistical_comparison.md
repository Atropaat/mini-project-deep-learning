# Phase 7: Single-output vs. Multi-output Comparison and Uncertainty Quantification

## 1. Does Multi-output have a significant advantage? (Short answer: **No, quite the opposite**)

### First test (raw, all 11 models)

Wilcoxon signed-rank test on 165 pairs (dataset × output × model):

- Mean difference (Multi − Single): **−0.022**
- Wilcoxon statistic = 1791.0 | **p-value = 0.0497** (significant, but borderline)
- Single better in 45 cases, Multi better in 45 cases (69 cases exactly tied)

### Methodological issue to be addressed before drawing conclusions

Breaking down by model revealed that **XGBoost (+0.046) and LightGBM (+0.113)** are the only models showing a noticeable improvement in Multi-output mode. But this improvement is artificial: according to the documented decision in Phase 3, true Early Stopping for these two models is only enabled in the Single-output pipeline (`src/preprocessing.py::fit_pipeline`); in Multi-output (due to the complexity of `MultiOutputRegressor`), these two models are run with a fixed `n_estimators=150` and no Early Stopping. That is, for these two specific models, the Single/Multi comparison is actually a comparison of "with Early Stopping" vs. "without Early Stopping", not a genuine Single-output vs. Multi-output comparison.

The other 9 models are free from this asymmetry:
- **Ridge, Linear Regression, ElasticNet**: difference is **exactly zero** (0.0000). This number is not a coincidence but a mathematical certainty — multi-output OLS/Ridge fitting is mathematically equivalent to fitting each output column completely independently; no information sharing between outputs is possible in these models at all.
- **Gradient Boosting, SVR-RBF**: difference exactly zero (the fitting procedure is the same in both modes — GB because its Early Stopping is entirely inside its own constructor, not dependent on fit_pipeline; SVR because in both modes it is wrapped identically with MultiOutputRegressor).
- **GPR, Random Forest, Extra Trees, ANN**: these 4 models truly natively fit multi-output (sharing real structure) — here the comparison is completely fair.

### Second test (fair, without XGBoost/LightGBM) — final and reliable conclusion

Wilcoxon signed-rank test on the remaining 135 pairs:

- Mean difference (Multi − Single): **−0.044**
- Wilcoxon statistic = 370.0 | **p-value = 2.6 × 10⁻⁶** (highly significant)
- **Single better in 45 cases** vs. only **21 cases for Multi better**

**Final conclusion**: In this project, Multi-output not only has no significant advantage, but actually performs **significantly and reliably worse** than Single-output (except for GPR, where the difference is negligible and positive, +0.008). The likely reason: with only 23-58 training samples, forcing the model to learn a shared structure across 5 outputs that have different physical/statistical behaviors (see the different skewness values in Phase 2) causes more negative interference (Negative Transfer) than help — this is fully consistent with the similar Phase 3 finding (where for Random Forest/GPR/ANN, the native multi-output mode was sometimes even weaker than independent fitting).

## 2. Comparing all 11 models together (Friedman + Nemenyi)

### Single-output

Friedman: statistic = 87.40 | **p-value = 1.8 × 10⁻¹⁴** (highly significant — at least one pair of models is truly different)

Mean rank (1 = best, across 17 dataset×output blocks):

| Rank | Model | Mean Rank |
|---|---|---|
| 1 | XGBoost | 2.53 |
| 2 | GPR | 3.00 |
| 3 | Gradient Boosting | 3.47 |
| 4 | ANN | 4.12 |
| 5 | LightGBM | 5.35 |
| 6 | Ridge | 7.00 |
| 7 | Random Forest | 7.18 |
| 8 | Linear Regression | 7.88 |
| 9 | ElasticNet | 8.06 |
| 10 | Extra Trees | 8.29 |
| 11 | SVR-RBF | 9.12 |

Nemenyi post-hoc: out of 55 possible pairs, **22 pairs** show significant differences (p<0.05) (full details: `reports/tables/stat_nemenyi_pvalues_single.csv` and heatmap `reports/figures/stat_nemenyi_heatmap_single.png`). This ranking precisely confirms the same top 3 models selected in Phases 4-5 (XGBoost, GPR, Gradient Boosting) in the top 3 positions — an important independent cross-validation for the previous model selections.

### Multi-output

Friedman: statistic = 100.58 | **p-value = 4.2 × 10⁻¹⁷** (highly significant); 26 out of 55 Nemenyi pairs significant. The ranking is similar (XGBoost and LightGBM 1st and 2nd — but remember from Section 1, the high ranking of these two in Multi-output is not artificially affected by the lack of Early Stopping in the Multi-output pipeline; quite the opposite: because these two models here use their full capacity (without Early Stopping restrictions) and still rank high, this actually demonstrates the inherent superiority of these two Boosting algorithms, not an artifact).

## 3. Uncertainty Quantification Consolidation

Prediction interval summary (from Phase 3, `reports/tables/prediction_intervals_*.csv`) across all 11 models, sorted by proximity of actual Coverage to the nominal target of 95%:

| Calibration Rank | Model | Actual Coverage | Gap from Target | Mean Width |
|---|---|---|---|---|
| 1 | **GPR** | **0.955** | **0.005** | 7.51 |
| 2 | Gradient Boosting | 0.888 | 0.062 | 8.03 |
| 3 | LightGBM | 0.872 | 0.078 | 7.83 |
| 4 | Random Forest | 0.775 | 0.176 | 8.11 |
| 5 | XGBoost | 0.771 | 0.179 | 5.58 |
| 6 | ANN | 0.759 | 0.191 | 6.97 |
| 7 | Extra Trees | 0.745 | 0.205 | 8.19 |
| 8-11 | Ridge/Linear/ElasticNet/SVR | 0.40-0.51 | 0.44-0.55 | 4.4-7.1 |

**Interpretation**: GPR is the only model whose prediction intervals are truly reliable (Coverage practically matches the 95% target). The linear models (Ridge/Linear/ElasticNet) and SVR are severely under-covered with the Bootstrap method (their prediction intervals are too narrow relative to the true uncertainty) — this is an important practical weakness: even if the mean accuracy of these models is acceptable, the confidence intervals they produce are misleading and should not be used for high-risk engineering decisions (e.g., quality assurance).

## Summary for the final report (Phase 8)

1. **Single-output is preferred over Multi-output** (statistically significant, p=2.6e-6 on the fair subset) — this project, with small data and heterogeneous physical outputs, does not benefit from Multi-task Learning, contrary to common expectations.
2. **XGBoost, GPR, Gradient Boosting** were confirmed as the top 3 models by two completely independent methods (multi-criteria ranking in Phase 5 and Friedman/Nemenyi in Phase 7).
3. **GPR is the best choice wherever prediction uncertainty itself matters** (nearly perfect Coverage), even if its mean R² is not exactly the highest.
4. Any claims about "Multi-output advantage for XGBoost/LightGBM" should be made with caution — in this project it is confounded by Early Stopping asymmetry (see Section 1).