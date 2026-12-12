"""Exact RBF SVM, forest, and boosted tree classifiers."""

from pathlib import Path

import joblib
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, log_loss
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.svm import SVC
from xgboost import XGBClassifier

from ..constants import CLASS_IDS, CLASS_NAMES
from ..data import subset
from ..imbalance import cap_normal, weights
from ..preprocessing import BeatPreprocessor
from .base import BaseECGModel

class ClassicalModel(BaseECGModel):
    family = "classical"

    def __init__(self, name: str, settings: dict):
        self.name = name
        self.settings = settings
        self.options = settings[name].copy()
        self.preprocessor = BeatPreprocessor(
            settings["features"]["mode"], scale=name == "svm_rbf", **settings["preprocessing"]
        )
        self.estimator = None
        self.temperature = 1.0
        self.s_score_multiplier = 1.0
        self.warm_start = None

    def fit(self, X_train, y_train, X_val=None, y_val=None, class_weight=None, callbacks=None) -> dict:
        weighted = class_weight is not False
        train = self.preprocessor.fit_transform(X_train) if self.warm_start is None else (
            self.preprocessor.transform(X_train)
        )
        val = self.preprocessor.transform(X_val) if X_val is not None else None
        # Preset metadata and inference multipliers are not estimator parameters.
        options = {k: v for k, v in self.options.items() if k not in {"decision_factors", "alpha", "s", "f"}}
        seed = self.settings["seed"]
        threads = self.settings["runtime"]["threads"]
        history = {}
        if self.name == "svm_rbf":
            cap = options.pop("normal_cap")
            candidates = options.pop("candidates")
            train, labels = cap_normal(train, y_train, cap, seed)
            if val is None:
                val, y_val = train, labels
                candidates = [options["C"]]
            val, y_val = subset(val, y_val, min(4500, len(y_val)), seed)
            best = -1.0
            grid = {}
            for i, c in enumerate(candidates, 1):
                model = SVC(**{**options, "C": c}, class_weight="balanced" if weighted else None,
                            probability=False, decision_function_shape="ovr", random_state=seed, cache_size=256)
                model.fit(train, labels)
                logits = self._logits(model, val)
                score = float(f1_score(y_val, model.classes_[logits.argmax(1)], labels=CLASS_IDS,
                                       average="macro", zero_division=0))
                grid[str(c)] = score
                if score > best:
                    self.estimator, best, best_logits = model, score, logits
                if callbacks:
                    callbacks(i, None, None, score)
            optimum = minimize_scalar(
                lambda t: log_loss(y_val, softmax(best_logits / t, axis=1), labels=self.estimator.classes_),
                bounds=(.04, 15), method="bounded",
            )
            self.temperature = float(optimum.x)
            history = {"validation_macro_f1": best, "grid": grid, "temperature": self.temperature}
            options["C"] = self.estimator.C
        elif self.name == "random_forest":
            tuning = options.pop("search", None)
            self.estimator = RandomForestClassifier(
                **options, class_weight="balanced_subsample" if weighted else None, random_state=seed, n_jobs=threads
            )
            if tuning:
                options.update(self._search(self.estimator, tuning, train, y_train))
                self.estimator.set_params(**options)
                history["search"] = {"space": tuning, "best": {key: options[key] for key in tuning}}
            self.estimator.fit(train, y_train)
        else:
            tuning = options.pop("search", None)
            if self.warm_start is not None:
                options["n_estimators"] = min(options["n_estimators"], 40)
            stopping = options.pop("early_stopping_rounds") if val is not None else None
            options.pop("early_stopping_rounds", None)
            self.estimator = XGBClassifier(
                **options, tree_method="hist", eval_metric="mlogloss", early_stopping_rounds=stopping,
                random_state=seed, n_jobs=threads,
            )
            if tuning:
                search_model = self.estimator.set_params(early_stopping_rounds=None, n_estimators=70)
                best_params = self._search(search_model, tuning, train, y_train)
                options.update(best_params)
                self.estimator.set_params(**options, early_stopping_rounds=stopping)
                history["search"] = {"space": tuning, "best": best_params}
            self.estimator.fit(
                train, y_train, sample_weight=weights(y_train, .5)[y_train] if weighted else None,
                eval_set=[(val, y_val)] if val is not None else None,
                xgb_model=self.warm_start, verbose=False,
            )
        self.options.update(options)
        if self.name != "svm_rbf":
            self.estimator.set_params(n_jobs=1)
        return history

    def _search(self, estimator, space: dict, train: np.ndarray, labels: np.ndarray) -> dict:
        seed = self.settings["seed"]
        train, labels = subset(train, labels, 20_000, seed)
        tuning = RandomizedSearchCV(estimator, space, n_iter=3, scoring="f1_macro",
                                    cv=StratifiedKFold(3, shuffle=True, random_state=seed),
                                    random_state=seed, n_jobs=1, refit=False)
        tuning.fit(train, labels)
        return tuning.best_params_

    @staticmethod
    def _logits(model: SVC, x: np.ndarray) -> np.ndarray:
        logits = model.decision_function(x)
        return np.column_stack((-logits, logits)) if logits.ndim == 1 else logits

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        def predict_chunk(chunk):
            values = self.preprocessor.transform(chunk)
            if self.name == "svm_rbf":
                return softmax(self._logits(self.estimator, values) / self.temperature, axis=1)
            return self.estimator.predict_proba(values)

        columns = np.asarray(self.estimator.classes_, dtype=np.intp)
        result = np.zeros((len(X), 5), dtype=np.float32)
        for start in range(0, len(X), 1024):
            stop = min(start + 1024, len(X))
            result[start:stop, columns] = predict_chunk(X[start:stop])
        return self.adjust_scores(adjust_s_scores(result, self.s_score_multiplier))

    def save(self, directory: Path) -> None:
        joblib.dump({"estimator": self.estimator, "temperature": self.temperature, "settings": self.settings,
                     "name": self.name, "options": self.options, "s_score_multiplier": self.s_score_multiplier},
                    directory / "model.joblib", compress=3)
        joblib.dump(self.preprocessor, directory / "preprocessor.joblib", compress=3)

    @classmethod
    def load(cls, directory: Path):
        state = joblib.load(directory / "model.joblib")
        result = cls(state["name"], state["settings"])
        result.estimator = state["estimator"]
        result.temperature = state["temperature"]
        result.s_score_multiplier = state.get("s_score_multiplier", 1.0)
        result.options = state["options"]
        result.preprocessor = joblib.load(directory / "preprocessor.joblib")
        return result


def adjust_s_scores(scores: np.ndarray, multiplier: float) -> np.ndarray:
    if multiplier == 1.0:
        return scores
    adjusted = scores.copy()
    adjusted[:, CLASS_NAMES.index("S")] *= multiplier
    return adjusted / adjusted.sum(axis=1, keepdims=True)
