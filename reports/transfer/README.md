# Ten heartbeat classifiers on independent INCART recordings

**XGBoost S-tuned led SVDB validation** with 84.06% N/S/V macro-F1. With its settings frozen, it also scored highest among the ten adapted variants on INCART at 78.19%. The gap over adapted XGBoost was just 0.44 percentage points. On the previously inspected SVDB holdout, adapted XGBoost led with 80.90%.

**The main remaining error is confusion between V and S.** The tuned XGBoost detected 1,806 of 1,959 S beats on INCART. Its 3,585 false S calls included 2,573 V, 1,008 N and 4 F beats. The decision rule cut false S calls from 10,907 to 3,585 for this retrained model, losing 72 true S detections. Its shipped predecessor had 1,267 false S calls but detected only 122 S beats. An always-N classifier would achieve 87.38% accuracy. The tuned model scored zero F1 for F and Q. The high overall accuracy hides these limitations.

All tables use percentages except the false S count. NSV averages F1 across N, S and V. F1 (5) includes F and Q with undefined scores set to zero. Before means the shipped model with the original window. After includes mixed training and the new window, plus a validation-tuned decision rule when timing exists. The raw rows in the CSVs isolate the retrained versions before applying the rule. Every before/after pair uses the same beats.

## INCART lead II

| Model | Acc. before | Acc. after | NSV before | NSV after | F1 (5) after | S precision | S recall | False S | V recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| xgboost-s-moderate | 92.71 | 96.50 | 59.58 | 78.19 | 46.91 | 33.50 | 92.19 | 3,585 | 77.89 |
| xgboost | 92.87 | 96.49 | 58.67 | 77.75 | 46.65 | 32.29 | 92.24 | 3,789 | 77.49 |
| cnn1d-optimized | 91.89 | 95.70 | 62.76 | 74.09 | 44.45 | 26.70 | 95.10 | 5,114 | 69.20 |
| random_forest | 93.03 | 95.45 | 57.11 | 73.78 | 44.27 | 26.16 | 91.48 | 5,059 | 71.03 |
| random_forest-optimized | 91.20 | 94.67 | 57.82 | 73.59 | 44.34 | 26.56 | 91.32 | 4,946 | 78.94 |
| mlp | 64.40 | 95.47 | 44.30 | 72.79 | 43.67 | 23.78 | 94.84 | 5,955 | 69.66 |
| cnn1d | 80.45 | 94.76 | 54.39 | 72.62 | 45.73 | 23.45 | 97.04 | 6,206 | 70.28 |
| mlp-optimized | 86.32 | 95.36 | 54.53 | 72.20 | 43.67 | 23.71 | 94.95 | 5,985 | 66.90 |
| svm_rbf | 84.21 | 94.30 | 55.36 | 70.80 | 43.32 | 22.67 | 92.96 | 6,210 | 71.49 |
| svm_rbf-optimized | 84.70 | 94.05 | 55.04 | 70.36 | 42.70 | 23.05 | 92.70 | 6,062 | 69.92 |

[Full results for INCART lead II](incart_scores.csv)

## SVDB holdout

| Model | Acc. before | Acc. after | NSV before | NSV after | F1 (5) after | S precision | S recall | False S | V recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| xgboost | 91.07 | 96.01 | 48.39 | 80.90 | 48.54 | 58.62 | 70.41 | 840 | 86.27 |
| xgboost-s-moderate | 89.69 | 95.84 | 47.15 | 79.90 | 47.94 | 57.33 | 66.63 | 838 | 86.66 |
| cnn1d-optimized | 84.93 | 95.50 | 49.64 | 77.00 | 46.20 | 58.60 | 52.84 | 631 | 85.20 |
| cnn1d | 76.14 | 95.05 | 43.95 | 76.96 | 46.18 | 59.06 | 80.41 | 942 | 80.14 |
| svm_rbf-optimized | 77.31 | 94.03 | 44.93 | 73.93 | 44.36 | 57.61 | 82.66 | 1,028 | 84.13 |
| svm_rbf | 76.31 | 93.24 | 44.31 | 72.02 | 43.21 | 56.18 | 82.78 | 1,091 | 84.42 |
| mlp-optimized | 82.09 | 94.44 | 39.98 | 68.74 | 41.25 | 49.89 | 38.70 | 657 | 85.78 |
| random_forest | 93.45 | 94.67 | 54.67 | 68.53 | 41.12 | 46.65 | 55.21 | 1,067 | 67.58 |
| random_forest-optimized | 84.84 | 93.93 | 42.19 | 66.97 | 40.18 | 44.23 | 50.83 | 1,083 | 81.01 |
| mlp | 62.89 | 93.59 | 34.00 | 64.83 | 38.90 | 48.06 | 38.88 | 710 | 88.32 |

[Full results for SVDB holdout](test_scores.csv)

## MIT-BIH official test

| Model | Acc. before | Acc. after | NSV before | NSV after | F1 (5) after | S precision | S recall | False S | V recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| xgboost | 98.41 | 98.25 | 92.22 | 91.82 | 91.37 | 92.29 | 73.20 | 34 | 93.51 |
| xgboost-s-moderate | 98.36 | 98.16 | 92.45 | 91.66 | 91.00 | 85.15 | 77.34 | 75 | 93.85 |
| random_forest-optimized | 98.13 | 98.09 | 91.54 | 91.52 | 90.37 | 90.85 | 73.20 | 41 | 94.41 |
| mlp-optimized | 98.11 | 97.89 | 91.26 | 90.56 | 88.74 | 80.80 | 76.44 | 101 | 95.37 |
| random_forest | 97.79 | 97.56 | 90.34 | 89.73 | 86.72 | 94.24 | 64.75 | 22 | 91.37 |
| cnn1d-optimized | 97.78 | 97.71 | 89.32 | 89.04 | 88.28 | 73.36 | 74.28 | 150 | 92.68 |
| svm_rbf-optimized | 97.59 | 97.22 | 89.26 | 88.55 | 87.85 | 69.65 | 79.68 | 193 | 95.10 |
| svm_rbf | 96.90 | 95.56 | 86.91 | 84.75 | 81.62 | 53.04 | 83.09 | 409 | 95.10 |
| mlp | 86.70 | 95.05 | 71.63 | 83.46 | 78.72 | 69.88 | 63.85 | 153 | 89.23 |
| cnn1d | 88.85 | 95.36 | 71.81 | 82.32 | 79.96 | 69.69 | 56.65 | 137 | 88.88 |

[Full results for MIT-BIH official test](mit_scores.csv)

## Protocol

- Use the [previous SVDB split](../svdb/split.json) with 46 training, 16 validation and 16 test recordings. Combine 69,643 MIT training beats with 30,000 stratified SVDB training beats. Both RBF SVMs keep the project's cap of 15,000 N beats, leaving 31,017 training examples. Use the same 36,621 validation beats for all models.
- Use the pinned [PhysioNet INCART 1.0.0 archive](https://physionet.org/content/incartdb/1.0.0/) only for external evaluation. All 75 recordings use lead II resampled from 257 to 125 Hz. Reference annotations supply locations. Apply the existing symbol map and original window end check, yielding 175,797 beats (153,607 N, 1,959 S, 20,006 V, 219 F, 6 Q). The fixed map excludes 32 lowercase n annotations, one B and 12 rhythm markers. No INCART labels were used to select settings. Annotations are required, so this evaluates beat classification separately from detection.
- Use windows of 1.2 times local median spacing before adaptation and 1.4 after. Add five RR inputs and 21 context features as in the [precision study](../svdb/precision/README.md). Reuse the context XGBoost estimator. Retrain its S-tuned counterpart, two forests and two SVMs using the preset settings. Keep both CNN and both MLP feature extractors frozen. Replace their final classifiers with new trained heads on the 64 learned waveform features and standardized timing inputs. This is transfer learning. The experiments do not update deployed weights.
- For SVMs and neural heads, apply the corresponding preset score adjustments when available. Forests also retain their preset decision factors. XGBoost uses missing values for absent timing. The other families use zero after standardization on continuous training records plus an availability flag. Timing requires neighboring beats including future context. Disable timing rules on the 21,892 unordered MIT test rows. The MIT split lacks patient IDs. SVDB has already informed development. Only INCART serves as the new external check.
- Search S score cutoffs and preceding-RR to 51-beat median limits to maximize validation precision, retaining at least 65.12% S recall when feasible. Otherwise retain within three points of that model's unfiltered validation recall. All ten met the shared floor. Lock the winner by validation NSV F1. No parameters were revised after evaluating INCART. The previous relative-only and five-RR XGBoost methods appear as additional controls in the INCART CSV.

[Rules](rules.json) · [Validation](validation_scores.csv) · [Validation before rule](validation_raw.csv)

## Reproduction

Run the [SVDB preparation and transfer experiment](../svdb/README.md) and [precision follow-up](../svdb/precision/README.md) first. Then run the following from the repository root using Python 3.12 with the same dependencies.

```sh
python -m scripts.transfer_compare --workers 2
```

The script downloads the archive to data/raw/incart.zip or uses an existing verified copy. It writes training products, predictions, JSON confusion matrices and CSV reports to .local/all. Use a clean working directory for research outputs. Keep locally trained Joblib files private and only load trusted models. No source recordings or estimator binaries are committed.
