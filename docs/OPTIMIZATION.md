# Five-model optimization study

**Goal.** Improve Macro-F1, the equal-weight average of F1 for N, S, V, F and Q. Precision measures how often a predicted label was correct. Recall measures how many beats of that true class were found. F1 combines both, so a high recall accompanied by many false positives can still give a low F1.

## Data and selection

We retained the original 187-sample Kaggle MIT-BIH CSVs, seed 42, 500 reserved examples, 69,643 fitting beats, 17,411 validation beats and 21,892 official test beats. The RBF SVM retains the original cap of 15,000 N examples within the fitting split. There are no additional databases, synthetic beats or changes to the validation or test class proportions.

The [training script](../scripts/fit_candidates.py) runs a bounded set of configurations. Each family also gets a trial with its original fitted parameters and adjusted decision scores. Existing feature transformations are reused for the classical models. Neural preprocessing fits only the training partition.

| Family | What varies |
|---|---|
| XGBoost | Depth, learning rate, S and F training multipliers on top of square-root inverse-frequency weighting. Validation log loss controls early stopping. |
| Random Forest | Tree count, depth, leaf size and sample weights, including S and F multipliers. |
| RBF SVM | C, gamma and class weighting. The original score temperature is retained. |
| MLP | Width, dropout, batch size, learning rate, weight decay, class weighting and focal loss. |
| 1D-CNN | A narrower first stage with a wider kernel and six pooled positions trained from scratch, or fine-tuning the original global-pooling network with focal loss. |

The weighting exponent controls how much more emphasis a rare beat gets. At zero each beat has the same initial weight. At one the weights are proportional to inverse class frequency. S and F training factors, where used, multiply these weights.

[Selection](../scripts/select_candidates.py) scales each class score, then renormalizes the five scores. N stays at 1 because only relative scores affect the winning class. Up to three coordinate passes over S, F, V and Q maximize validation Macro-F1. The candidate with the best adjusted validation Macro-F1 is frozen for each family. These are decision scores, not calibrated probabilities.

## Release criteria

The [evaluation script](../scripts/evaluate_candidates.py) checks the five original confusion matrices against the existing benchmark, then compares frozen candidates to those original models. The separate moderate XGBoost option is retained unchanged. To add an Optimized option we require all three conditions.

1. Validation Macro-F1 increases.
2. The lower endpoint of the paired 95% interval for test Macro-F1 change exceeds zero.
3. No class loses more than two percentage points of test F1.

The two-point limit is a project choice. Individual precision or recall may still fall. The paired bootstrap draws 4,000 samples within true classes and keeps each beat's two predictions paired. These exploratory intervals are per comparison, without correction for multiple models. The existing test split has been used in previous studies and informs release decisions. The CSV lacks patient IDs, so these beat-level results cannot establish generalization to unseen patients. This educational project is unsuitable for clinical decisions.

## Test outcomes

| Family | Original Macro-F1 | Candidate Macro-F1 | Decision |
|---|---:|---:|---|
| RBF SVM | 86.16% | 89.13% | Published |
| Random Forest | 88.09% | 90.54% | Published |
| XGBoost | 91.57% | 91.24% | Study only |
| MLP | 65.72% | 89.81% | Published |
| 1D-CNN | 67.93% | 89.25% | Published |

MLP false F predictions fell from 1,022 to 28, while true F detections fell from 145 to 119 out of 162. The CNN cut false F predictions from 581 to 29 and found 127 instead of 142. Random Forest increased F detections from 119 to 126 and reduced false F predictions from 52 to 28. Its S recall rose by 6.83 points while S precision fell by 4.47. SVM improved S precision and recall, with a 0.06-point reduction in Q F1.

The new XGBoost candidate found 434 of 556 S beats but only 120 of 162 F beats. Its overall Macro-F1 fell and F-class F1 lost 2.05 points. Both original XGBoost and the separate S-tuned moderate preset remain available.

## Reproduce

Install the pinned project requirements and place the original train and test CSVs in data/raw. Run from the repository root with a fresh scratch directory. The last command writes reports, eligible preset bundles and the registry. Original bundles remain untouched.

```powershell
foreach ($model in 'svm_rbf','random_forest','xgboost','mlp','cnn1d') {
    python -m scripts.fit_candidates $model ../trials
    python -m scripts.select_candidates $model ../trials
}
python -m scripts.evaluate_candidates ../trials
python -m pytest -q
python -m ruff check
python -m scripts.export_for_app
```

See the [class table](../artifacts/reports/multiclass.csv) and [complete results](../artifacts/reports/multiclass.json). Changes in the table are percentage points. The JSON includes the winning trial ID for each model, the validation metrics and score factors for each trial, and the original and candidate test metrics. Hardware and library differences can change fitted parameters.
