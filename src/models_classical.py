from sklearn.ensemble import RandomForestClassifier
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from .config import SEED


def build_model(name, quick=False, exact=False, weighted=True):
    weight = "balanced" if weighted else None
    if name == "svm":
        if exact or quick:
            return make_pipeline(StandardScaler(), SVC(C=10, kernel="rbf", class_weight=weight, probability=True, random_state=SEED))
        return make_pipeline(
            StandardScaler(),
            Nystroem(kernel="rbf", n_components=512, random_state=SEED, n_jobs=4),
            LogisticRegression(max_iter=350, class_weight=weight, random_state=SEED),
        )
    if name == "rf":
        return RandomForestClassifier(
            n_estimators=64 if quick else 200, max_depth=24, random_state=SEED, n_jobs=4,
            class_weight="balanced_subsample" if weighted else None,
        )
    if name == "xgb":
        return XGBClassifier(
            n_estimators=80 if quick else 400, max_depth=6 if quick else 8, learning_rate=0.08,
            subsample=0.8, colsample_bytree=0.8, objective="multi:softprob", eval_metric="mlogloss",
            tree_method="hist", early_stopping_rounds=12, random_state=SEED, n_jobs=4,
        )
    raise ValueError(f"Unknown feature model {name}.")
