# Reducing false S predictions

The previous mixed XGBoost + RR classifier produced 3,580 false S predictions and detected 1,210 of 1,690 actual S beats. Its labels matched the previous run on every test row. All comparisons below retain all 38,820 beats across the same 16 SVDB test recordings, including 848. The original shipped XGBoost had only 332 false positives but detected just one S beat.

| Rule | False S | True S | Precision S | Recall S | F1 S | Accuracy | Macro-F1 NSV |
|---|---:|---:|---:|---:|---:|---:|---:|
| Previous mixed RR | 3,580 | 1,210 | 25.26% | 71.60% | 37.35% | 89.02% | 70.29% |
| Probability threshold alone | 3,317 | 1,085 | 24.65% | 64.20% | 35.62% | 89.35% | 69.46% |
| Previous model + timing rule | 890 | 1,118 | 55.68% | 66.15% | 60.47% | 95.68% | 78.91% |
| Lower S training weight | 4,222 | 1,129 | 21.10% | 66.80% | 32.07% | 87.14% | 68.42% |
| Context + timing rule | 840 | 1,190 | 58.62% | 70.41% | 63.98% | 96.01% | 80.90% |
| Relative + timing rule | 810 | 1,068 | 56.87% | 63.20% | 59.87% | 95.80% | 79.76% |

## Selection and interpretation

The training sample, seed, preprocessing and recording split are unchanged. The search maximized pooled validation S precision subject to S recall at least 65.12%, three percentage points below the previous validation recall. This is an experimental constraint. The lower-weight model missed that floor even before thresholding. Validation selected **relative_gate** with 81.12% precision and 65.42% recall. On test, recall fell below the validation floor. The [paired intervals](intervals.json) use 4,000 paired resamples of 16 recordings for this frozen selection minus baseline. They do not include model-selection uncertainty.

**context_gate** looks promising for independent replication. It removed 2,740 false S predictions while losing 20 net true S detections. It produced 54 false S calls on recording 848 compared with 2,572 previously, accounting for 91.9% of the reduction. Records 804 and 893 still produced 386 and 230 false calls. No record-specific exceptions were used. Five-class macro-F1 rose from 42.17% to 48.54%. Neither method identified F or Q correctly on this partition.

The test results had already been inspected in the earlier investigation. These are exploratory comparisons. Preserve the validation choice and check both frozen rules on new independent recordings before changing the app. MIT-BIH is a beat-level benchmark without patient identifiers. On MIT, timing is missing and the timing rule is disabled. The context estimator scored 98.25% accuracy and 91.37% five-class macro-F1 there. This cannot establish patient-independent performance or validate timing on isolated CSV rows.

## Methods

- Lower S multiplies the prior training weights of S examples by 0.6. Other experiments keep prior weights.
- Relative replaces five timing inputs with 21 features based on ratios, local ranks and dispersion in centered windows of 11, 51 and 151 intervals. Context appends them to the original five. All timing is computed per recording before sampling. These comparisons assume annotated beat locations and future context.
- Only an S winner can be demoted. If its score is below the cutoff or the preceding interval divided by its centered 51-interval median exceeds the limit, use the highest scoring other class. Threshold-only rules omit the ratio condition. Cutoffs are in [plan.json](plan.json). Relative uses 0.58 and 0.88. Context uses 0.56 and 0.88.
- [Validation](validation.csv), [all test comparisons](test.csv), [MIT check](mit.csv) and [per-record results for the validation selection](record_errors.csv) include the detailed comparisons.

## Reproduce

First follow the [transfer study](../README.md) to generate the prior results. Then run the following from the project root.

```sh
python -m scripts.svdb_precision --workers 3
```

Use an empty new path with --out for additional runs. The default output is .local/precision. It contains offline estimators, the frozen plan, metrics and predictions. The script checks saved-model prediction parity and the identity of baseline labels before reporting. No changes to the app or model registry are required.
