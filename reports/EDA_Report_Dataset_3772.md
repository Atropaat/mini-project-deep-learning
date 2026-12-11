# Exploratory Data Analysis Report — Dataset 3772.xlsx

**Number of samples:** 36 | **Inputs:** Tool Shape, Rotational Speed, Plunging Speed, Composite Volume Fraction | **Outputs:** Si Particle Size, Hardness, wear rate, Ultimate Compression Strength, Elongation

Full tables are available in `reports/tables/*_3772.csv` and figures in `reports/figures/3772/`.

## 1. First note: constant feature

Similar to Dataset 0136, the `Composite Volume Fraction (%)` column is also constant here, except that its value is 1 (rather than 0). This means Datasets 0136 and 3772 are essentially two ends of a spectrum: one containing samples without composite reinforcement and the other containing reinforced samples, both following the same input experimental design. The sample numbers also confirm this: this dataset includes samples 37 to 72, which is a direct continuation of the numbering from Dataset 0136 (samples 1 to 36). For this reason, this column should also be excluded from modeling in this dataset.

## 2. Descriptive statistics and comparison with Dataset 0136

Since the input experimental design is identical, it is interesting to directly compare the outputs with Dataset 0136 (CVF=0):

| Output | Mean in 3772 (CVF=1) | Mean in 0136 (CVF=0) |
|---|---|---|
| Si Particle Size | 48.0 | 91.1 |
| Hardness | 86.08 | 80.97 |
| wear rate | 5.54 | 7.89 |
| Ultimate Compression Strength | 149.29 | 130.06 |
| Elongation | 14.58 | 12.28 |

The pattern is completely one-sided and physically logical: reinforced composite samples (CVF=1) have finer Si particles, are harder, wear less, have higher compressive strength, and also exhibit greater ductility. This is exactly the same direction of effect we saw in the correlation section of Dataset 0172 (CVF positive with Hardness/UCS and negative with Si Particle Size/wear rate) — the three datasets corroborate each other, consistent not only statistically but also physically.

In terms of dispersion, Si Particle Size in this dataset also has the highest relative CV (44.72%), exactly like the other two datasets.

## 3. Normality of distributions

The pattern in this dataset is almost identical to Dataset 0136: the five main outputs are diagnosed as normal by all three tests (Shapiro p-values between 0.03 and 0.54, except for Si Particle Size which is more borderline but still not rejected by any of the three tests). Plunging Speed is again the only input that none of the tests confirm as normal — since it is a discrete design variable, the same explanation from Dataset 0136 applies here as well.

## 4. Correlations — the same familiar pattern, this time slightly stronger

The differences between Pearson and Spearman for the strongest variable pairs are all below 0.04, meaning the relationships are again largely linear:

| Variable 1 | Variable 2 | Pearson | Interpretation |
|---|---|---|---|
| Hardness | wear rate | -0.940 | Higher hardness, less wear |
| Si Particle Size | wear rate | +0.943 | Coarser particles, more wear |
| Si Particle Size | Hardness | -0.927 | Coarser particles, lower hardness |
| Rotational Speed | Si Particle Size | -0.861 | Higher tool rotational speed refines particle size (better mixing/breakdown) |
| Rotational Speed | wear rate | -0.751 | (Indirect consequence of the above chain) |

Interesting point: the absolute magnitude of the Hardness–wear rate and Si Particle Size–Hardness coefficients in this dataset is slightly **stronger** than in Dataset 0136 (e.g., -0.927 vs. approximately -0.952, but the Rotational Speed–Si Particle Size relationship appears more clearly here: -0.861 vs. -0.852 in Dataset 0136). This could indicate that in the presence of composite reinforcement (CVF=1), the effect of process parameters on the microstructure (particle size) manifests more stably/predictably.

## 5. Outliers

According to `outlier_report_3772.csv`:

- Univariate IQR flagged two samples, both in the Elongation column: samples 54 and 66.
- Isolation Forest again flagged many (20 out of 36 samples), with the same explanation of not being conservative on small data that we saw in the previous two datasets.
- LOF detected no samples as outliers.
- **2 samples** (54 and 66) were flagged by at least two methods simultaneously — interestingly, sample 54 also appeared as an outlier in Elongation in Dataset 0172 (which contains the same sample with a different index), meaning this is a recurring anomaly in this particular sample's Elongation, not a random occurrence.

## 6. Summary for subsequent phases

- The `Composite Volume Fraction (%)` column should also be excluded from the modeling pipeline for this dataset (it is constant, this time equal to 1).
- The causal chain Rotational Speed → Si Particle Size → Hardness → wear rate is consistently observed across all three datasets; this should be used in the XAI phase as a key checkpoint for physical validation of the models — if the final model's SHAP/Feature Importance does not show this chain, it raises concerns.
- Sample 54 (in the Elongation column) has appeared as an outlier in two different datasets and warrants more serious case-by-case investigation than the others, without being removed.