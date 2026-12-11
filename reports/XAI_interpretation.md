# Scientific Interpretation of XAI Results (Phase 6)

Dataset: 0136 | Models: GPR, XGBoost, Gradient Boosting (top 3 models of the project) | Targets: Hardness (HV), wear rate, Elongation (%)

This report answers the 5 questions from page 10 of the project documentation, based on actual computed numbers (not general explanations) in `reports/tables/xai_*.csv` and `reports/figures/xai/`.

## 1. Which input has the greatest effect?

**Rotational Speed** consistently, across all 3 targets and all 3 models, ranks 1st in SHAP importance:

| Target | GPR (mean|SHAP|) | XGBoost | Gradient Boosting |
|---|---|---|---|---|
| Hardness (HV) | 3.60 | 3.81 | 3.83 |
| wear rate | 0.64 | 0.69 | 0.72 |
| Elongation (%) | 1.72 | **0.06** | 0.71 |

Note: For Elongation, the importance of Rotational Speed drops sharply in XGBoost (0.06 vs. 1.72 in GPR) — this is consistent with the Phase 3-4 finding that Elongation was the weakest output across all 3 datasets; the XGBoost model effectively has little "confidence" in this feature for this particular output, rather than having replaced it with another feature (the other features also have low SHAP values — see the full CSV).

`Composite Volume Fraction (%)` across all 3 targets and all 3 models has exactly **SHAP = 0.000** — a direct and quantitative confirmation of the Phase 2 finding (this column is constant in Dataset 0136 and carries no information).

## 2. Is the effect positive or negative?

From the SHAP Dependence Plots (`shap_dependence_top_feature.png`) and raw correlations (Phase 2):

| Target | Direction of Rotational Speed effect | Pearson r |
|---|---|---|
| Hardness (HV) | **Positive** (higher rpm -> harder) | +0.74 |
| wear rate | **Negative** (higher rpm -> less wear) | -0.77 |
| Elongation (%) | Negative and weak | -0.31 |

## 3. Is the effect linear or nonlinear?

Pearson and Spearman for Rotational Speed are approximately equal (Hardness: 0.74 vs. 0.75; wear rate: -0.77 vs. -0.80) — meaning the **main effect is largely monotonic and close to linear**, not strongly curved. This is consistent with the SHAP Dependence Plot shape (roughly an ascending/descending line, without a U-shape or direction change). For Elongation, this agreement is weaker (0.31 vs. 0.38) — indicating a relatively monotonic relationship but with more noise/scatter, not necessarily true nonlinearity.

## 4. Is there interaction between inputs?

**Yes, and very consistently**: the strongest interaction pair according to SHAP Interaction Values (`shap_interaction_heatmap.png`) across all 3 targets and both tree-based models (XGBoost, Gradient Boosting) is always **Rotational Speed × Plunging Speed**:

| Target | XGBoost | Gradient Boosting |
|---|---|---|
| Hardness (HV) | 0.239 | 0.216 |
| wear rate | 0.036 | 0.050 |
| Elongation (%) | 0.009 | 0.124 |

This interaction is noticeably stronger for Hardness than for the other targets.

## 5. Is the result consistent with the physics of the friction stir process and composite behavior?

**Yes, from two independent aspects:**

- **Frictional heat**: In Friction Stir Processing, the heat input to the workpiece is a function of the combination of Rotational Speed *and* Plunging Speed together, not each alone — exactly the pattern that SHAP Interaction independently and data-drivenly discovered, without this physical relationship being given to the model in advance.
- **Archard's wear law**: The well-known relationship in tribology states that the wear rate is approximately inversely proportional to surface hardness. This project shows exactly that: Rotational Speed has a positive relationship with Hardness (+0.74) and a negative relationship with wear rate (-0.77) — meaning the higher the Hardness (more rpm), the lower the wear rate, exactly in the direction Archard predicts. This independent consistency between two different outputs (not a single statistical coincidence) provides strong evidence for the physical validity of the models, rather than merely a random statistical pattern in small data.