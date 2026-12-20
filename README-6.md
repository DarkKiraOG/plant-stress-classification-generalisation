# Which Measurements Carry the Most Information for Predicting Simulated Plant Stress?

A supervised machine-learning project for **IML 2026 Track A (Biology)**. The project investigates which environmental, physiological, and growth-related measurements are most useful for classifying simulated plant stress, and whether a smaller measurement panel can approach the performance of the full feature set.

> **Scope:** The dataset is simulated. The results describe predictive patterns in this dataset and should not be interpreted as causal findings or as evidence about real crops, cultivars, or field interventions.

## Research Questions

1. Which measurements carry the most information for predicting the three stress classes: `none`, `moderate`, and `severe`?
2. Can a reduced panel of measurements approach the performance of the full feature set?
3. Are the selected measurements stable when the model is evaluated on a growing condition excluded from training?

Feature importance is interpreted as **predictive relevance**, not as a causal effect. The dataset does not provide measurement-cost information, so the project does not establish that a smaller panel is cheaper to collect.

## Dataset

The analysis uses the IML 2026 Track A simulated plant-stress dataset, cited in the project report:

- [Dataset source on Kaggle](https://www.kaggle.com/datasets/samarjeetsinghmalik/iml2026-track-a-simulated-plant-stress)

The dataset contains 4,200 labelled training observations from four growing conditions and 1,800 unlabelled test observations from two previously unseen conditions. The target has three classes: `none`, `moderate`, and `severe`.

**The dataset files are not included in this repository.** They are kept separate from the code and results because redistribution permission has not been established. Obtain `train.csv`, `test.csv`, and `sample_submission.csv` from the original source or course-provided materials, and check the applicable dataset licence and course rules before using or redistributing them. The presence of a source link does not itself grant permission to redistribute the data.

## Methodology

### Preprocessing

- Numerical features are median-imputed and standardised.
- Categorical features (`cultivar` and `sensor_batch`) are imputed using the most frequent value and one-hot encoded, with unknown categories ignored.
- The final model additionally uses missingness indicators for all numerical features.
- `harvest_yield_loss_pct` is excluded because it is measured at harvest and would introduce information unavailable at the prediction-time stress assessment.
- Identifiers and `growing_condition` are used for indexing, checks, or validation grouping, not as model predictors.
- Preprocessing is fitted within the validation pipeline to avoid fitting transformations on held-out folds.

### Validation design

The primary evaluation uses **four-fold Leave-One-Group-Out (LOGO) validation**, with `growing_condition` as the group. Each of the four training conditions is held out once. Feature selection is nested inside the outer training data: permutation importance is estimated across the remaining conditions, and the outer held-out condition is not used to choose its feature panel.

Macro-F1 is the primary metric because the three target classes are imbalanced. Accuracy is reported as a secondary metric. Pooled out-of-fold (OOF) Macro-F1 is calculated by combining predictions from all four held-out conditions; it is distinct from the unweighted mean of the four fold scores.

### Models and experiments

The project compares:

- Dummy Classifier (most-frequent-class baseline)
- L2 Logistic Regression
- Linear Support Vector Machine
- Linear Discriminant Analysis (LDA)

The experiments examine full, compact, and extended feature panels; the contribution of `days_after_sowing`; and the effect of adding numerical missingness indicators.

## Results

### Baseline model comparison

Pooled OOF Macro-F1 using the full feature set and ordinary imputation:

| Model | Pooled OOF Macro-F1 |
|---|---:|
| Dummy Classifier | 0.2409 |
| Logistic Regression | 0.7422 |
| LDA | 0.7195 |
| Linear SVM | 0.6833 |

### Feature-panel comparison

Logistic Regression results with ordinary imputation:

| Feature panel | Numerical features | Categorical features | Pooled OOF Macro-F1 |
|---|---:|---:|---:|
| Compact | 3 | 2 | 0.6687 |
| Extended | 4 | 2 | 0.7159 |
| Full | 16 | 2 | 0.7422 |

The extended panel retains approximately 96.5% of the full model's pooled OOF Macro-F1 while using four rather than sixteen numerical predictors. It does not fully match the full model.

The four measurements in the extended panel are `days_after_sowing`, `soil_moisture_vwc_pct`, `leaf_area_cm2`, and `plant_height_cm`. These measurements appeared in the top five permutation-importance positions in all four outer folds.

### Final model

The selected final estimator is full-feature L2 Logistic Regression with numerical missingness indicators, fitted on all 4,200 labelled training records.

| Metric | Result |
|---|---:|
| Pooled OOF Macro-F1 | **0.7469** |
| OOF accuracy | **0.7993** |

Adding missingness indicators increased pooled OOF Macro-F1 from 0.7422 to 0.7469 for Logistic Regression. The improvement was modest and was not uniform across all four growing conditions.

The final OOF class-level F1 scores were approximately 0.89 for `none`, 0.65 for `moderate`, and 0.70 for `severe`. Moderate and severe stress remained harder to distinguish than the no-stress class.

### Kaggle submission

The final prediction file contains 1,800 rows and was reported in the project report as scoring **0.6983 on the public leaderboard (10th place at the time of submission)**. This leaderboard score is separate from the grouped OOF estimates. The hidden test labels are unavailable, so test accuracy and test Macro-F1 cannot be calculated from this project.

The machine-readable experiment log is available at [`results/experimental_results.csv`](results/experimental_results.csv), if included in the repository. The submitted predictions are in [`results/submission.csv`](results/submission.csv), if publication is permitted by the applicable course or competition rules.

## Repository Structure

```text
plant-stress-classification/
├── README.md
├── requirements.txt
├── notebooks/
│   └── IML_Midterm_Track_A_documented.ipynb
├── report/
│   └── Quayim_IML_Report_Final.pdf
└── results/
    ├── experimental_results.csv
    └── submission.csv                 # optional; check sharing rules first
```

## Reproducing the Analysis

The notebook was run in Google Colab. It expects the following three files at the paths shown:

```text
/content/train.csv
/content/test.csv
/content/sample_submission.csv
```

To rerun the analysis:

1. Obtain the three dataset files from the original source or course materials, subject to their applicable terms.
2. Open `notebooks/IML_Midterm_Track_A_documented.ipynb` in Google Colab.
3. Upload `train.csv`, `test.csv`, and `sample_submission.csv` to `/content/`.
4. Select **Runtime → Run all**.

The notebook regenerates the experiment log and `submission.csv`, and its final packaging cells create a `track_a_outputs` directory and ZIP archive containing the principal analysis outputs.

The recorded runtime was Python 3.13.18 with the package versions listed in `requirements.txt`. The notebook uses random state 42 for Logistic Regression, Linear SVM, and permutation-importance repetitions. No GPU was used. Runtime depends on the allocated Colab CPU.

If you do not have authorised access to the dataset files, the notebook cannot be rerun from scratch. The report and experiment log document the completed analysis, but they are not a substitute for the original inputs.

## Limitations

- The dataset is simulated; the results do not establish real-world agronomic relationships.
- Only four growing conditions are available for grouped validation, so fold variability is based on a small number of domain-level observations.
- The test conditions are unseen and hotter than the training conditions, making test prediction an extrapolation problem.
- Class imbalance and condition-specific class composition affect the metrics; moderate and severe stress are harder to classify reliably.
- Permutation importance can be affected by correlation between predictors and does not measure causal influence.
- Measurement costs are not provided, so the practical cost advantage of a reduced panel is unknown.

## References

The full report contains the background literature and references used in the analysis. The dataset citation recorded in that report is:

Ashoka University. *IML 2026 Track A simulated plant-stress dataset*. Monsoon 2026. [Kaggle dataset](https://www.kaggle.com/datasets/samarjeetsinghmalik/iml2026-track-a-simulated-plant-stress).
