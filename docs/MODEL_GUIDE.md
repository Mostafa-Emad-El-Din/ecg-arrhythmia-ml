# CardioTrace model guide

CardioTrace takes **one pre-segmented ECG heartbeat** and estimates its beat type. In the app, a CSV can contain many beats, one per row. An image must contain a crop of a single beat. The software is a course research prototype. A beat estimate cannot diagnose a person or rule out an arrhythmia.

To try it, open **Predict**, select **Sample labeled beats**, and click **Run predictions**. The table shows the model’s prediction and the saved answer for each beat. Turn on **Compare all six base models** to see where their answers differ. [Open CardioTrace](https://cardiotrace-team8.streamlit.app/Predict)

## From input to answer

An ECG waveform is a series of voltage measurements over time. In this project a **sample** is one amplitude value. Each digital beat has **187 values at 125 samples per second**, including any zeros added to make the row the same length as other beats. A labeled CSV includes one extra value containing the true class. [CSV reader and predictor](../src/ecgml/inference.py) · [Class and sampling constants](../src/config.py)

| Label | Meaning in this project |
|---|---|
| `0` / `N` | Normal-class beat |
| `1` / `S` | Supraventricular ectopic beat, which starts above the ventricles |
| `2` / `V` | Ventricular ectopic beat, which starts in the ventricles |
| `3` / `F` | Fusion beat, where normal and ventricular impulses combine |
| `4` / `Q` | Unclassifiable or paced beat |

```mermaid
flowchart LR
    CSV[ECG samples or CSV] --> V[Validate each 187-value row]
    V --> P[Apply the selected model's preprocessing]
    P --> M[Run the fitted model]
    M --> C[Return the highest-scoring beat class]
    IMG[Single-beat image crop] --> E[Extract the waveform]
    E --> I[Run the image model and aligned reference]
    I --> A[Return a research estimate or Inconclusive]
```

**Training** means learning a model’s internal weights or rules from known examples. A **hyperparameter** is a setting chosen before or during training, such as tree depth or learning rate. CardioTrace uses training beats to fit the models, validation beats to choose settings and checkpoints, and the official test beats to compare the fitted models. The splitter reserves 500 training-file beats for the adaptation demo, then sets aside 20% of the rest for validation using seed `42`. [Data split](../src/ecgml/data.py) · [Training settings](../configs/default.yaml) · [Model training](../src/ecgml/train.py)

The three classical models see **178 inputs** per beat. These combine 84 engineered features, such as peak width and signal energy, with 94 waveform values taken from every other sample. The three neural networks see all 187 waveform samples. The SVM and MLP standardize their inputs with statistics learned from training examples. [Shared preprocessing](../src/ecgml/preprocessing.py) · [Feature extraction](../src/ecgml/features.py)

## The six models for digital beats

The settings below describe the models shipped with the Streamlit app. Some values in `configs/default.yaml` are starting settings or candidates. Each model’s `meta.json` records what was selected during training. [Default settings](../configs/default.yaml) · [Saved model registry](../artifacts/registry.json)

### 1. RBF support vector machine

An SVM learns boundaries between beat classes. Its **radial basis function** compares two beats by how close their standardized measurements are. This lets the boundaries bend around groups with different waveform shapes.

| Setting | Shipped value and meaning |
|---|---|
| `C` | `100`, selected from `1`, `10`, `100`. Larger `C` penalizes mistakes during fitting more strongly. |
| `gamma` | `scale`. Scikit-learn sets how quickly similarity falls off using the input dimensions and variance. |
| `normal_cap` | `15,000`. The search and fit limit the number of N examples and use balanced class weights. |
| Temperature | About `0.309`. The app rescales the SVM’s raw scores before turning them into comparable scores. These are pseudo-confidence scores. |

Open `ClassicalModel.fit` to find the SVM branch and `predict_proba` to see the score conversion. [SVM code](../src/ecgml/models/classical.py#L31) · [Saved SVM settings](../artifacts/models/svm_rbf/meta.json)

### 2. Random Forest

A decision tree asks a sequence of yes-or-no questions about beat measurements. Random Forest fits many trees on resampled training data with random subsets of features available for each split. It averages the trees’ class scores to make a prediction.

| Setting | Shipped value and meaning |
|---|---|
| `n_estimators` | `180` trees. |
| `max_depth` | `24`. Limits how many levels of questions a tree can use. |
| `min_samples_leaf` | `4`. A final decision group must contain at least four training examples. |
| `class_weight` | `balanced_subsample`. Each tree gives minority classes more weight based on its resampled rows. |

The forest code creates the estimator, searches a few settings and fits the selected version. [Random Forest code](../src/ecgml/models/classical.py#L67) · [Saved Random Forest settings](../artifacts/models/random_forest/meta.json)

### 3. XGBoost

XGBoost also builds decision trees. It adds them one at a time, using each new tree to reduce errors left by the current model. This is the default model shown when the app opens for digital beats.

| Setting | Shipped value and meaning |
|---|---|
| `n_estimators` | Up to `500` boosting rounds. Early stopping selected round `221` for inference in the shipped bundle. |
| `max_depth` | `8` per tree. |
| `learning_rate` | `0.12`, selected from `0.08`, `0.10`, `0.12`. This scales how much a new tree changes the model. |
| `subsample` and `colsample_bytree` | `0.8` each. Training uses a random 80% share of rows per boosting iteration and features per tree. |
| `early_stopping_rounds` | `18`. Training can stop after 18 rounds without an improvement in validation log loss. |

The code uses the histogram tree method and weights examples to give less common beat classes more influence. [Digital XGBoost code](../src/ecgml/models/classical.py#L78) · [Saved XGBoost settings](../artifacts/models/xgboost/meta.json)

### 4. MLP neural network

The **multilayer perceptron** treats the beat as a list of 187 numbers. Each dense layer mixes all its input values and passes the result to the next layer. The final five numbers are scores for the five classes.

The layer sizes are **187 → 256 → 128 → 64 → 5**. The first two hidden layers use batch normalization and dropout of `0.30`. Dropout temporarily leaves out some activations during training to limit dependence on particular connections. The shipped network has **90,373 trainable parameters**. [MLP architecture](../src/models_deep.py#L13) · [Saved MLP settings](../artifacts/models/mlp/meta.json)

### 5. One-dimensional CNN

A **convolutional neural network** slides small learned filters along the beat. A filter can respond to a short pattern, such as a sharp change in amplitude, wherever it occurs. Pooling shortens the sequence. Near the end, averaging summarizes the remaining responses before classification.

The convolution layers use **32, 32, 64, 64 and 128 channels** with filter widths of **7, 5, 5, 3 and 3 samples**. Two max-pooling stages shorten the sequence by about half each time. Dropout is `0.20` and `0.25` after those stages, and `0.30` in the classification head. The network has **61,669 trainable parameters**. [1D-CNN architecture](../src/models_deep.py#L26) · [Saved 1D-CNN settings](../artifacts/models/cnn1d/meta.json)

### 6. 1D-CNN with bidirectional LSTM

This model first uses a CNN to detect short patterns, then passes the resulting sequence to an **LSTM**. The LSTM processes it in both time directions so it can relate earlier and later parts of the same beat. An attention layer learns how much each time position should contribute to the final score.

Two residual CNN blocks produce **32 then 64 channels**. The **two-layer bidirectional LSTM** uses **64 hidden units per direction** and `0.25` dropout. Attention combines the 128 values per time position, and the final head uses `0.30` dropout before producing five class scores. The network has **211,334 trainable parameters**. [Residual blocks and CNN–BiLSTM architecture](../src/models_deep.py#L40) · [Saved CNN–BiLSTM settings](../artifacts/models/cnn_lstm/meta.json)

#### Shared neural-network training settings

All three neural models trained with **Adam** for up to **8 epochs** using batches of **256 beats**. An epoch is one pass through the training rows. The starting learning rate was **0.001**, and weight decay was **0.0001**. Training uses class-weighted cross-entropy, which penalizes wrong class scores while giving rare classes greater influence. The trainer keeps the checkpoint with the best validation Macro-F1. Learning-rate reduction uses patience `2` and early stopping uses patience `6`. Waveform augmentation and the weighted sampler were off for these saved bundles. [PyTorch trainer](../src/ecgml/models/deep.py#L31) · [Default neural settings](../configs/default.yaml#L33)

## The separate classifier for ECG images

1. `read_image_beat` opens a PNG or JPEG, finds the dark trace against the background, uses the crop duration to resample it at **125 Hz**, and pads it to 187 values. Check the recovered waveform in the app before predicting. [Image reader](../src/ecgml/image.py#L33)
2. `crop_features` locates the strongest local deflection. It measures waveform shape and slope in a fixed window around that point. A separate XGBoost model scores those crop features. Its training waveform crops come from annotated MIT-BIH records with simulated crop shifts, noise and polarity variation. [Image features and model](../src/ecgml/image_prediction.py#L34) · [Image training script](../scripts/train_image_model.py)
3. The digital XGBoost model supplies a second estimate after the main deflection is moved near the start of its input. The app displays an illustrative class if the two agree and **Inconclusive** if they disagree. The crop usually cannot show how early the beat was relative to its neighbors, which matters for premature atrial beats. [Agreement and alignment](../src/ecgml/image_prediction.py#L22)

The image model uses **250 rounds**, depth **5**, learning rate **0.085**, `subsample=0.9`, `colsample_bytree=0.9`, and seed **42**. Its model file is `artifacts/image_model.ubj`. The trainer includes examples both with and without surrounding-beat timing. The deployed crop path supplies missing values for those timing features. [Image training parameters](../scripts/train_image_model.py#L79)

On 765 digitally rendered crops from the image model’s held-out records, the app produced **162 correct estimates, 130 incorrect estimates, and 473 inconclusive results**. The image feature is for demonstration and experimentation. [Image evaluation notes](../README.md#run-locally)

## How to read the digital benchmark

**Accuracy** is the fraction of all test beats classified correctly. **Recall** for one class is the fraction of its actual beats the model detected. **Macro-F1** gives each class the same weight by averaging its F1 value, which combines precision and recall. Macro-F1 is especially useful here because about 83% of the original training examples belong to class N. [Full benchmark](../artifacts/reports/benchmark.json)

| Model | Test accuracy | Macro-F1 |
|---|---:|---:|
| XGBoost | 98.41% | 0.916 |
| Random Forest | 97.79% | 0.881 |
| RBF SVM | 96.90% | 0.862 |
| 1D-CNN + BiLSTM | 93.92% | 0.767 |
| 1D-CNN | 88.85% | 0.679 |
| MLP | 86.70% | 0.657 |

The table uses **21,892 digital test beats**. The processed Kaggle split lacks patient identifiers, so we cannot establish that the train and test patients are disjoint. These results describe the packaged digital benchmark and have limited applicability to new patients or ECG photos. [Benchmark notes and data sources](../README.md#official-test-benchmark)

## Follow the code in a live demo

1. **Start locally.** Install the project dependencies in Python 3.12, then run `python -m streamlit run app/Home.py` from the repository root. Bundled examples and fitted models let you demo the app without downloading the full training dataset. [Local setup](../README.md#run-locally)
2. **Trace a prediction.** Start in `2_Predict.py`, then follow `read_beats_csv` and `Predictor.predict`. The registry points to the matching model bundle. The fitted preprocessor applies the same transformation used during training. [Predict page](../app/pages/2_Predict.py) · [Inference](../src/ecgml/inference.py) · [Registry](../src/ecgml/registry.py)
3. **Explain a result.** Pick one sample beat and say which model ran, which class it gave the highest score, and whether the saved answer agrees. Show Macro-F1 and minority-class recall on the Benchmarks page when asked how well the models work. [Benchmarks page](../app/pages/3_Benchmarks.py)
4. **Show adaptation if needed.** The Retrain page uses a labeled upload, holds back examples for checking, and mixes some prior training beats back in during adaptation. The session stores the adapted bundle separately. [Retrain page](../app/pages/4_Retrain.py) · [Adaptation logic](../src/ecgml/retrain.py)

You can also run a prediction without opening Streamlit. Execute this from the repository root after installing `requirements.txt`.

```python
from src.ecgml.inference import Predictor, read_beats_csv

beats = read_beats_csv("data/shipped/sample_beats_labeled.csv")
model = Predictor.load("xgboost")
result = model.predict(beats.X[:1])
print("Predicted class:", result.pred_names[0])
print("Reference label ID:", beats.y[0])
```
