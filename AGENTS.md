# ECG project instructions

Use PLAN.md for project contracts. Work on the feature branch in verified phases and commit each phase. Keep the five Streamlit base classifiers, five Streamlit pages, and inference API usable without the Kaggle CSVs. Keep the existing browser and API entry points compatible.

Use the configured seed. Fit scalers, features, augmentation, and resampling on training data after the split. Select parameters on validation data. Reserve the official test set for final reports and read-only comparisons, and label any deliberately simulated adaptation experiment separately. Keep zero padding consistent. State the beat-level, non-patient-independent evaluation caveat. Report only computed results.

Keep raw data, untrusted uploads, private user artifacts and secrets out of Git. Verify saved-model parity and never load an unsigned uploaded pickle. Run the app smoke tests, pytest and ruff before publishing.
