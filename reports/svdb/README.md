# SVDB transfer study

**Mixed training with RR intervals found 1,210 of 1,690 S beats, up from one with the original XGBoost.** It also flagged 3,580 other beats as S. Only 25.26% of its S predictions were correct. Keep the deployed classifier unchanged.

## Results on the same 16 held-out SVDB recordings

All columns except counts are percentages. NSV is the unweighted mean of F1 for N, S and V, counting errors involving F or Q. The five-class mean includes all five classes with undefined F1 set to zero. F and Q have only 2 and 26 examples respectively. Both scored zero F1 for the selected model.

| XGBoost experiment | Accuracy | NSV F1 | Five-class F1 | S precision | S recall | V recall | False S |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original, 1.2× RR | 91.07 | 48.39 | 29.03 | 0.30 | 0.06 | 79.45 | 332 |
| Longer window, 1.4× RR | 92.60 | 51.82 | 31.09 | 1.12 | 0.12 | 77.41 | 176 |
| Mixed | 91.34 | 58.64 | 35.18 | 9.32 | 7.63 | 83.35 | 1,255 |
| Mixed + augmentation | 92.31 | 61.15 | 36.69 | 11.07 | 7.87 | 83.35 | 1,068 |
| **Mixed + RR** | **89.02** | **70.29** | **42.17** | **25.26** | **71.60** | **84.81** | **3,580** |
| Continue with replay | 89.26 | 58.08 | 34.85 | 8.66 | 11.89 | 83.25 | 2,121 |
| SVDB only | 78.91 | 52.33 | 31.40 | 7.44 | 28.17 | 79.94 | 5,921 |
| SVDB only + RR | 88.26 | 67.18 | 40.31 | 24.66 | 73.61 | 82.86 | 3,800 |

The original model's 91.07% here applies to the 38,820-beat test partition. The earlier 85.31% figure used all 184,490 eligible beats, including the current training and validation records. The two populations have different class mixes. Predicting N every time would score 92.93% accuracy on this partition.

- **False alarms cluster by recording.** Record 848 accounts for 2,572 false S calls (71.84%). Records 848, 804 and 893 together account for 93.80%. All were retained. The model called 3,486 N beats S. S precision dropped from 73.08% on validation to 25.26% on test.
- **The overall gain is clearer than the isolated effect of timing.** The NSV F1 difference against original was +21.90 percentage points (paired 95% interval +8.42 to +38.54). Against mixed training without timing, the gain was +11.65 points (−0.01 to +28.54). The latter interval includes zero. These are exploratory percentile intervals over 4,000 paired resamples of 16 whole recordings, pooling the sampled confusion matrices each time.
- **The original MIT-BIH benchmark changed little.** On the 21,892 official test beats with missing RR values, accuracy went from 98.41% to 98.24% and five-class Macro-F1 from 91.57% to 90.89%. S recall went from 72.84% to 73.38%. The original confusion matrix matched the checked-in report.
- **Waveform-only selection was unstable.** SVDB-only training led the waveform-only candidates on validation (64.90% NSV F1) and fell to 52.33% on test. The longer window improved NSV F1 for only four of the ten shipped classifiers. It should not be applied globally.

## Protocol and limitations

1. Start with the shipped bundles from commit `94e6e2f`, the [Kaggle heartbeat files](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) and [PhysioNet SVDB 1.0.0](https://physionet.org/content/svdb/1.0.0/). Sort and shuffle 78 recording IDs using seed 42. Assign 46 to training, 16 to validation and 16 to testing. The partitions have 109,049, 36,621 and 38,820 eligible beats. The public archive is checked by SHA-256. Eligibility was reconstructed from the raw annotations and original window rule because the earlier prediction file was unavailable. The counts and reported validation scores reproduced.
2. Use annotated beat locations. Resample both channels from 128 to 125 Hz. The reference pipeline finds the first-channel maximum within five samples of the annotation and estimates median peak spacing within 10-second blocks. Exclude 92 beats whose original 1.2× window runs past the recording end. Keep those same eligible rows across variants, mask out-of-bounds values, normalize and zero-pad to 187 samples. This measures classification given beat locations. It does not evaluate a beat detector.
3. Select preprocessing on SVDB validation using frozen XGBoost. Among 11 variants, the 1.4× median window improved NSV F1 from 49.24% to 52.26%. S recall was still only 0.96%. For the six training comparisons use 30,000 stratified SVDB training beats, with 69,643 MIT training beats for mixed fits. Replay continues the original best trees with 60,000 MIT examples and the SVDB sample. Augmentation adds 15,000 shifted, scaled and noise-perturbed training examples. Early stopping monitors validation log loss. Rank models by validation NSV F1 before evaluating test data.
4. RR features are previous and next interval, trailing ten-interval mean, previous-to-mean ratio and trailing standard deviation. Endpoints use the recording median for the missing interval. MIT rows receive five missing values because their temporal order is unknown. Timing availability can identify the source dataset. The next beat and block statistics require offline context. An unordered CSV of individual beats cannot reproduce this timing signal.
5. Mixed + RR led validation at 83.55% NSV F1. Check the saved models against in-memory predictions, check for exact duplicate waveforms between sampled SVDB training and evaluation, then compute held-out metrics. This is supervised domain adaptation. The split separates SVDB recordings, while the earlier full-database benchmark had already characterized SVDB. Kaggle's beat-level split lacks patient IDs. Patient-independent generalization and clinical use are unsupported.

For a follow-up, evaluate a precision constraint on grouped training folds and test the frozen decision rule on a new independent cohort. Do not tune on record 848 or remove it from this evaluation.

## Reproduce with Python 3.12

From the project root, run the following commands. The app does not require WFDB.

```sh
python -m pip install -r requirements.txt wfdb==4.3.0
python -m scripts.download_data
python -m scripts.svdb_transfer --workers 3
python -m scripts.svdb_verify .local/svdb-transfer
```

If Kaggle requires a manual download, place `mitbih_train.csv` and `mitbih_test.csv` under `data/raw/`. The SVDB script downloads the pinned archive to `data/raw/svdb/svdb.zip` or accepts that archive in place. Use `--workers 1` for lower memory use and `--out .local/another-run` for a fresh output folder.

The run writes raw predictions, full metrics and the two selected XGBoost UBJ estimators to the ignored output directory. For inference, first apply `Predictor.load("xgboost").model.preprocessor.transform(waves)`. Append the five timing columns with `with_rr` only for the RR estimator. The UBJ files hold estimators only. They are kept separate from the Streamlit registry.

[Split](split.json) · [Selections](selection.json) · [Window validation](preprocessing_validation.csv) · [Training validation](training_validation.csv) · [All test comparisons](external_test.csv) · [Per-record errors](per_record.csv) · [Paired intervals](paired_intervals.csv) · [MIT check](mit_check.csv)

[Follow-up study on reducing false S predictions](precision/README.md)
