import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from lightgbm import LGBMClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from config import (
    CV_FOLDS,
    DATA_DIR,
    FEATURES,
    HYBRID_MODELS,
    LABEL_MAP,
    LOWER_BOUNDS,
    MODELS_DIR,
    PARAM_KEYS,
    RANDOM_STATE,
    UPPER_BOUNDS,
)


def load_dataset():
    df = pd.read_csv(DATA_DIR / "hard_rock_pillar_dataset.csv")
    assert df["Label"].map(LABEL_MAP).equals(df["y"])
    X = df[FEATURES].to_numpy(dtype=float)
    y = df["y"].to_numpy(dtype=int)
    fold = df["split_fold"].to_numpy(dtype=int)
    ids = df["id"].to_numpy(dtype=int)
    return X, y, fold, ids


def build_pipeline(name, params, smote=True):
    if name in HYBRID_MODELS + ["LGBM"]:
        clf = LGBMClassifier(random_state=RANDOM_STATE, verbose=-1, n_jobs=1, **params)
    elif name == "SVM":
        clf = SVC(probability=True, random_state=RANDOM_STATE, **params)
    elif name == "BPNN":
        clf = MLPClassifier(random_state=RANDOM_STATE, max_iter=1000, **params)
    elif name == "KNN":
        clf = KNeighborsClassifier(n_jobs=1, **params)
    else:
        raise ValueError(f"Unknown model: {name}")

    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("smote", SMOTE(random_state=RANDOM_STATE) if smote else "passthrough"),
            ("clf", clf),
        ]
    )


def verify_class_order(model):
    assert list(model.named_steps["clf"].classes_) == [0, 1, 2]
    assert list(model.classes_) == [0, 1, 2]
    return model


def fit_fold(name, params, smote, X, y, fold, val_fold=0):
    mask = (fold > 0) & (fold != val_fold)
    model = build_pipeline(name, params, smote).fit(X[mask], y[mask])
    return verify_class_order(model)


def cross_validate_model(name, params, smote, X, y, fold):
    scores = []
    for k in range(1, CV_FOLDS + 1):
        model = fit_fold(name, params, smote, X, y, fold, val_fold=k)
        pred = model.predict(X[fold == k])
        scores.append(float((pred == y[fold == k]).mean()))
    return scores


def decode_params(x):
    clipped = np.clip(x, LOWER_BOUNDS, UPPER_BOUNDS)
    params = {
        k: float(v) if k == "learning_rate" else int(np.round(v))
        for k, v in zip(PARAM_KEYS, clipped)
    }
    params["num_leaves"] = min(params["num_leaves"], 2 ** params["max_depth"] - 1)
    return params


def load_pretrained(name):
    return verify_class_order(joblib.load(MODELS_DIR / f"{name}_pipeline.joblib"))
