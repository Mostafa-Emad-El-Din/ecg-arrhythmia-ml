# Six-minute demo

| Time | Demo |
|---|---|
| 0:00–0:30 | Open Home. Introduce the five AAMI classes and the educational research scope. |
| 0:30–1:25 | Open Explore data. Toggle log scale, inspect the class imbalance, compare N with S or V, and inspect a feature. |
| 1:25–2:45 | Select the labeled demo in Predict and compare all five models. Inspect an individual beat, its true label, scores, and downloaded prediction table. |
| 2:45–4:05 | Open Benchmarks and interpret Macro-F1, S/V recall, the confusion matrix, S false positives, and the difference between accuracy and Macro-F1. |
| 4:05–5:35 | Open Retrain. Show the 500 reserved MIT-BIH training beats and replay settings. Explain that session adaptation is optional. The five submitted models are ready to use. |
| 5:35–6:00 | Explain the absence of patient IDs and why the benchmark cannot establish clinical or patient-independent performance. |

For the Q&A, XGBoost detected 425 S beats with 42 false alarms. SVM detected 15 more but generated 128 extra false alarms. Both used the same 556 true S beats in the test split.
