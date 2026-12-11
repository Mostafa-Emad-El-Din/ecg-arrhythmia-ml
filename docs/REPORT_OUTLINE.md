# ECG heartbeat classification report

1. **Abstract.** Summarize the five-class task, six-model comparison, best official-test Macro-F1, and beat-level evaluation caveat.
2. **Introduction.** Explain the research objective and five AAMI beat categories.
3. **Dataset.** Describe the processed MIT-BIH data, 125 Hz sampling, fixed row width, zero-padding, class imbalance, and absence of patient identifiers. Include the class counts and waveforms from `artifacts/eda/`.
4. **Methods.** Describe optional smoothing, standardization, morphology and wavelet features, training-only imbalance methods, six model architectures, and validation-based selection.
5. **Experimental setup.** Describe the reserved demo pool and the remaining 80/20 split, independent official test evaluation, bootstrap intervals, and CPU timing protocol.
6. **Results.** Lead with Macro-F1 and S/V recall. Report kappa, MCC, average precision, latency, and model size. Use the tables in `artifacts/reports/benchmark.json`.
7. **Robustness.** Discuss noise, baseline wander, amplitude scaling and shifts using the robustness plots. Distinguish the adaptation simulation and ablations from the main benchmark.
8. **Application.** Explain CSV validation, the individual beat viewer, benchmarks, and uploaded-data adaptation. Present before/after results on both held-out sets.
9. **Limitations and ethics.** Discuss patient independence, Q-class heterogeneity, severe imbalance, model-score calibration, and the educational use limit.
10. **Conclusion.** Summarize observed trade-offs and propose a record-wise external evaluation.
11. **References.** Moody and Mark, 2001, *The impact of the MIT-BIH Arrhythmia Database*. Kachuee, Fazeli and Sarrafzadeh, 2018, *ECG Heartbeat Classification*. Goldberger et al., 2000, *PhysioBank, PhysioToolkit, and PhysioNet*. ANSI/AAMI EC57:2012, *Testing and reporting performance results of cardiac rhythm and ST-segment measurement algorithms*.
