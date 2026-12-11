# Exploratory Data Analysis Report — Dataset 0172.xlsx

**Number of samples:** 72 | **Inputs:** Tool Shape, Rotational Speed, Plunging Speed, Composite Volume Fraction | **Outputs:** Si Particle Size, Hardness, wear rate, Ultimate Compression Strength, Elongation

Full tables are available in `reports/tables/*_0172.csv` and figures in `reports/figures/0172/`.

## 1. What is this dataset?

Before any analysis, an important structural point must be made: the input experimental design (Tool Shape, Rotational Speed, Plunging Speed) in this dataset is exactly the same 36 combinations as in Datasets 0136 and 3772, except that here Composite Volume Fraction takes both values 0 and 1 — meaning this dataset is the same basic experimental design repeated once on samples without reinforcement (0%) and once on reinforced samples (100% of the second level), resulting in 72 samples. This dataset is the only place where the effect of Composite Volume Fraction can be examined directly and within the dataset itself.

## 2. Descriptive statistics

- The means and standard deviations of the design inputs (Tool Shape, Rotational Speed, Plunging Speed) are approximately equal to those of the other two datasets — naturally, since it's the same experimental design repeated twice.
- **Si Particle Size** has the highest relative dispersion (CV ≈ 79%) and a fairly large positive skewness (1.06); this is due to the combination of two subpopulations (CVF=0 and CVF=1) within one column, making the distribution bimodal/skewed — a point to keep in mind when interpreting normality for this column.
- Hardness, UCS, and Elongation have reasonable relative dispersions close to the same range as the other two datasets.

## 3. Normality of distributions

Important point in this section: **none of the four inputs** (Tool Shape, Rotational Speed, Plunging Speed, Composite Volume Fraction) nor **Si Particle Size** were diagnosed as normal by any of the three tests (Shapiro p-values approximately 0 for all). The reason for this is clear: because this dataset is a combination of two subpopulations (CVF=0 and CVF=1), columns whose behavior differs between these two groups (especially Si Particle Size) show a bimodal distribution rather than a unimodal one, which no normality test will diagnose as normal.

In contrast, Hardness (p=0.77), wear rate (p=0.05, borderline), UCS (p=0.97), and Elongation (p=0.10) are either confirmed as normal or at least not rejected by all three tests — meaning these four outputs have maintained reasonable distributional behavior despite the combination of two subgroups.

## 4. Correlations and the effect of Composite Volume Fraction

Comparing Pearson and Spearman shows that most relationships in this dataset are also largely linear (differences typically below 0.05), with one notable exception: the pair `Composite Volume Fraction – Si Particle Size` has the largest difference between Pearson and Spearman (about 0.09). Since CVF is a binary variable (0/1), its correlation with continuous variables is better viewed as a "mean difference between two groups" rather than a classical linear relationship; this is why a slight difference between the two correlation measures is natural here and does not necessarily indicate nonlinearity of a continuous relationship.

Table of the effect of Composite Volume Fraction on outputs (Pearson, all significant with p<0.05):

| Output | Correlation coefficient with CVF | Direction of effect |
|---|---|---|
| Si Particle Size | -0.77 | Increasing CVF is associated with reduced Si particle size |
| wear rate | -0.81 | Increasing CVF reduces wear rate |
| Ultimate Compression Strength | +0.50 | Increasing CVF increases compressive strength |

These three relationships are consistent with each other: higher composite volume fraction is associated with finer Si particles and greater hardness/strength, which is exactly the same causal chain we saw in Dataset 0136 (finer particles → greater hardness → less wear).

The strongest overall relationship in the dataset remains the same familiar pattern from the other two datasets:

| Variable 1 | Variable 2 | Pearson |
|---|---|---|
| Si Particle Size | wear rate | +0.956 |
| Hardness | wear rate | -0.834 |
| Si Particle Size | Hardness | -0.793 |

## 5. Outliers

According to `outlier_report_0172.csv`:

- Univariate IQR flagged only two samples: sample No. 3 (in Si Particle Size) and sample No. 54 (in Elongation).
- Isolation Forest flagged a relatively large number (37 out of 72 samples, nearly half the data) as outliers — again the same pattern of this method not being conservative with default settings on small data that we saw in Dataset 0136.
- LOF detected only 2 samples as outliers.
- **4 samples** (Nos. 3, 54, 63, and 69) were detected as outliers by **at least two methods** simultaneously; these are the best candidates for manual inspection (without removal).

## 6. Summary for subsequent phases

- This dataset is the only opportunity to directly measure the effect of Composite Volume Fraction — in the other two datasets this feature is constant.
- The presence of two subpopulations (CVF=0/1) explains why some columns (especially Si Particle Size) are not normal; in the modeling phase, Scaling should still be performed only on the Train set of each Fold, but this dual-group nature should be kept in mind during EDA.
- Samples 3, 54, 63, and 69 are candidates for case-by-case investigation but will not be removed from modeling.