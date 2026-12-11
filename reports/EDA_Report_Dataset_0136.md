# Exploratory Data Analysis Report — Dataset 0136.xlsx

**Number of samples:** 36 | **Inputs:** Tool Shape, Rotational Speed, Plunging Speed, Composite Volume Fraction | **Outputs:** Si Particle Size, Hardness, wear rate, Ultimate Compression Strength, Elongation, Temperature, Strain

The full numerical tables for this report are available in `reports/tables/*_0136.csv` and figures in `reports/figures/0136/`. Only the summary and interpretation are provided here.

## 1. First note: constant feature

The `Composite Volume Fraction (%)` column is equal to zero throughout this dataset (mean 0, variance 0). This means this feature provides no information about the outputs and should be ignored in any subsequent stage (Feature Importance, correlation, etc.); reporting it as an "important" feature or even as "ineffective with zero variance" in later analyses would be misleading — it should effectively be excluded from analysis because it has a constant value and the model cannot learn any pattern from it.

## 2. Descriptive statistics

Several points from the descriptive statistics table (`descriptive_stats_0136.csv`):

- **Hardness (HV)** and **Ultimate Compression Strength** have relatively low dispersion (coefficient of variation CV around 7% and 12%), meaning they are more homogeneous compared to the other outputs.
- **Si Particle Size** with CV ≈ 44% is the most spread/dispersed output in relative terms — which is natural since this variable is a process design/input parameter that has been deliberately varied over a wide range.
- Skewness of all outputs ranges from -0.18 to 0.63, meaning none have severe skewness; this is consistent with the normality test results below.
- Kurtosis of all inputs is negative and relatively large (between -1.52 and -1.54), meaning the input distributions are flat and close to uniform rather than bell-shaped — since these are designed experimental levels (DOE levels) rather than random measurements, this behavior is completely logical.

## 3. Normality of distributions

According to `normality_tests_0136.csv`:

- For the five main outputs (Si Particle Size, Hardness, wear rate, UCS, Elongation) and both additional outputs of this dataset (Temperature, Strain), all three tests (Shapiro-Wilk, Anderson-Darling, KS) do not reject normality (Shapiro p-values between 0.19 and 0.72). This means the assumption of normality for the outputs in this dataset is reasonable.
- **Plunging Speed** is the only column that none of the three tests confirm as normal (Shapiro p ≈ 0). This is a design input with a limited number of levels, not a continuous random variable, so its non-normality was expected and is not a data issue.
- Tool Shape and Rotational Speed also show non-normality by Shapiro but are not rejected by KS — since these are also discrete/design inputs, this inconsistency between tests was expected.

## 4. Correlations — linear or nonlinear?

Comparing Pearson (linear) and Spearman/Kendall (monotonic/rank-based) in `correlation_*_0136.csv`, the differences between Pearson and Spearman coefficients for the strongest variable pairs are always less than 0.06. This means **the relationships between variables in this dataset are largely linear**, not strongly nonlinear — a point that directly answers one of the main questions of the project document (whether the input-output relationship is linear or nonlinear).

Strongest relationships (Pearson, all three tests consistent):

| Variable 1 | Variable 2 | Pearson coefficient | Mechanical interpretation |
|---|---|---|---|
| Hardness | wear rate | -0.960 | The higher the hardness, the lower the wear rate — fully consistent with the known tribological behavior of metals/composites |
| Si Particle Size | wear rate | +0.953 | Coarser Si particles lead to higher wear (abrasive effect of hard, coarse particles) |
| Si Particle Size | Hardness | -0.952 | Increasing Si particle size reduces hardness; this itself explains why the two relationships above are directionally aligned |
| wear rate | Strain | -0.914 | Samples with higher fracture strain have lower wear rate (indicating greater toughness) |

The 95% Kendall confidence intervals for these pairs are all narrow and well away from zero (e.g., Hardness–wear rate: tau = -0.86 with CI between -0.90 and -0.78), so these relationships are statistically reliable and not dependent on the chance of a few outlier samples.

**Physical summary:** The likely causal chain is that Si particle size affects hardness, and hardness in turn affects wear rate and fracture strain. This is consistent with the metallurgical knowledge of particle-reinforced composites: finer particles lead to more uniform distribution and higher hardness.

## 5. Outliers

According to `outlier_report_0136.csv`:

- **IQR** and **LOF** detected no samples as outliers in this dataset.
- **Isolation Forest** with default settings flagged 18 out of 36 samples (half the data) as outliers — this number is clearly too high and shows that Isolation Forest with auto contamination is not conservative on this small dataset and should be interpreted with caution, not as definitive evidence of outliers.
- No sample was detected as an outlier by more than one method simultaneously.

**Conclusion:** No reliably confirmed outliers (with consensus across methods) were identified in this dataset. According to the project guidelines, in any case no samples are removed; if case-by-case investigation is needed, the full list of samples flagged by Isolation Forest is available in the CSV file.

## 6. Summary for subsequent phases

- The `Composite Volume Fraction (%)` column should be excluded from the modeling pipeline for this dataset (it is constant).
- The relationships are largely linear, so linear models (Linear Regression, Ridge) are expected to have reasonable baseline performance, and nonlinear models should be able to exceed this baseline; otherwise, it would be a sign of overfitting.
- Si Particle Size, Hardness, wear rate, and Strain are strongly correlated with each other; this potential multicollinearity should be taken into account when interpreting Feature Importance in the XAI phase.