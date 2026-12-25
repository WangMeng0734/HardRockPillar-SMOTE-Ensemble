import os
import random
from pathlib import Path

for _k in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

RANDOM_STATE = 1735
CV_FOLDS = 5
POPULATIONS = [20, 40, 60, 80, 100, 120]
MAX_ITER = 200

PARAM_KEYS = ["n_estimators", "learning_rate", "num_leaves", "max_depth"]
LOWER_BOUNDS = [5, 0.01, 2, 2]
UPPER_BOUNDS = [500, 0.30, 10, 10]

LABEL_MAP = {"Stable": 0, "Unstable": 1, "Failed": 2}
INV_LABEL_MAP = {0: "Stable", 1: "Unstable", 2: "Failed"}
CLASS_NAMES = ["Stable", "Unstable", "Failed"]
FEATURES = ["w", "h", "w/h", "UCS", "Ps"]
FEATURE_UNITS = ["w (m)", "h (m)", "w/h (-)", "UCS (MPa)", "Ps (MPa)"]
PROB_COLS = ["p_" + c for c in CLASS_NAMES]

HYBRID_MODELS = ["TOC-LGBM", "PLO-LGBM"]
ALL_MODELS = HYBRID_MODELS + ["LGBM", "BPNN", "KNN", "SVM"]


def set_seed(seed=RANDOM_STATE):
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
