import json
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import ParameterGrid

from config import ALL_MODELS, HYBRID_MODELS, MODELS_DIR, OUTPUT_DIR, PARAM_KEYS, PROB_COLS, set_seed
from src.metrics import compute_class_details, compute_metrics
from src.pipeline import cross_validate_model, fit_fold, load_dataset, load_pretrained

BASELINE_GRIDS = {
    "LGBM": {
        "n_estimators": [100, 300],
        "learning_rate": [0.05, 0.15],
        "num_leaves": [5, 10],
        "max_depth": [4, 8],
    },
    "BPNN": {
        "hidden_layer_sizes": [(32,), (64,), (32, 16), (64, 32)],
        "alpha": [0.0001, 0.01],
        "learning_rate_init": [0.001, 0.005],
    },
    "KNN": {
        "n_neighbors": [3, 5, 7, 11],
        "weights": ["uniform", "distance"],
        "metric": ["euclidean", "manhattan"],
    },
    "SVM": {
        "kernel": ["rbf", "poly"],
        "C": [0.5, 1, 10, 100],
        "gamma": ["scale", 0.1],
    },
}


def main():
    set_seed()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    X, y, fold, ids = load_dataset()
    test = fold == 0

    models = {}
    selected = {}
    tuning_rows = []

    for name in ALL_MODELS:
        if name in HYBRID_MODELS:
            m = load_pretrained(name)
            clf_params = m.named_steps["clf"].get_params()
            params = {k: clf_params[k] for k in PARAM_KEYS}
            cv_scores = cross_validate_model(name, params, True, X, y, fold)
            selected[name] = (params, float(np.mean(cv_scores)), float(np.std(cv_scores, ddof=1)))
            models[name] = m
        else:
            candidates = []
            for idx, params in enumerate(ParameterGrid(BASELINE_GRIDS[name])):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    scores = cross_validate_model(name, params, True, X, y, fold)
                candidates.append(
                    {
                        "model": name,
                        "candidate": idx,
                        "params": json.dumps(params),
                        "cv_mean": float(np.mean(scores)),
                        "cv_sd": float(np.std(scores, ddof=1)),
                        "_raw_params": params,
                    }
                )
            best = min(candidates, key=lambda r: (-r["cv_mean"], r["cv_sd"], r["candidate"]))
            for c in candidates:
                c["selected"] = c is best
                tuning_rows.append({k: v for k, v in c.items() if k != "_raw_params"})
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m = fit_fold(name, best["_raw_params"], True, X, y, fold)
            joblib.dump(m, MODELS_DIR / f"{name}_pipeline.joblib")
            selected[name] = (best["_raw_params"], best["cv_mean"], best["cv_sd"])
            models[name] = m

    pd.DataFrame(tuning_rows).to_csv(OUTPUT_DIR / "baseline_tuning.csv", index=False)

    comparison = []
    ablation = []
    per_class = []
    cm_all = []
    roc_all = []
    pred_frames = []

    for name in ALL_MODELS:
        params, cv_mean, cv_sd = selected[name]
        for use_smote in ([True, False] if name in HYBRID_MODELS else [True]):
            m = models[name] if use_smote else fit_fold(name, params, False, X, y, fold)
            pred = m.predict(X[test])
            prob = m.predict_proba(X[test])
            met = compute_metrics(y[test], pred, prob)

            df_p = pd.DataFrame(prob, columns=PROB_COLS)
            df_p.insert(0, "id", ids[test])
            df_p["true"] = y[test]
            df_p["pred"] = pred
            df_p["model"] = name
            df_p["smote"] = use_smote
            pred_frames.append(df_p)

            if name in HYBRID_MODELS:
                ablation.append({"model": name, "smote": use_smote, **met})
            if use_smote:
                comparison.append({"model": name, "cv_mean": cv_mean, "cv_sd": cv_sd, **met})
                pc, cm, roc = compute_class_details(name, y[test], pred, prob)
                per_class.extend(pc)
                cm_all.extend(cm)
                roc_all.extend(roc)

    pd.DataFrame(comparison).to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)
    pd.DataFrame(ablation).to_csv(OUTPUT_DIR / "smote_ablation.csv", index=False)
    pd.DataFrame(per_class).to_csv(OUTPUT_DIR / "per_class_metrics.csv", index=False)
    pd.DataFrame(cm_all).to_csv(OUTPUT_DIR / "confusion_matrices.csv", index=False)
    pd.DataFrame(roc_all).to_csv(OUTPUT_DIR / "roc_curves.csv", index=False)
    pd.concat(pred_frames, ignore_index=True).to_csv(OUTPUT_DIR / "test_predictions.csv", index=False)
    print("Baseline comparison and SMOTE ablation finished. Results saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
