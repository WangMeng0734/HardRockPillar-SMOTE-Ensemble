import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import freeze_support
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import psutil

from config import (
    HYBRID_MODELS,
    LOWER_BOUNDS,
    MAX_ITER,
    MODELS_DIR,
    OUTPUT_DIR,
    PARAM_KEYS,
    POPULATIONS,
    UPPER_BOUNDS,
    set_seed,
)
from optimizers import PLO, TornadoOptimizer
from src.metrics import compute_metrics
from src.pipeline import cross_validate_model, decode_params, fit_fold, load_dataset


def _run_single(model_name, pop_size, X_tr, y_tr, f_tr):
    set_seed()
    cache = {}
    history = []
    t0 = perf_counter()

    def eval_scores(x):
        params = decode_params(x)
        key = json.dumps(params, sort_keys=True)
        if key not in cache:
            cache[key] = cross_validate_model(model_name, params, True, X_tr, y_tr, f_tr)
        return cache[key]

    def objective(x):
        return float(1.0 - np.mean(eval_scores(x)))

    def record(it, x, cost):
        scores = eval_scores(x)
        history.append(
            {
                "model": model_name,
                "population": pop_size,
                "iteration": it,
                "fitness": float(cost),
                "cv_mean": float(np.mean(scores)),
                "cv_sd": float(np.std(scores, ddof=1)),
                "seconds": perf_counter() - t0,
                **decode_params(x),
            }
        )

    opt_fn = PLO if model_name == "PLO-LGBM" else TornadoOptimizer
    opt_fn(pop_size, MAX_ITER, LOWER_BOUNDS, UPPER_BOUNDS, len(PARAM_KEYS), objective, record)
    return history


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    X, y, fold, _ = load_dataset()
    train = fold > 0

    jobs = [(m, p, X[train], y[train], fold[train]) for m in HYBRID_MODELS for p in POPULATIONS]
    workers = max(1, min(6, len(jobs), psutil.cpu_count(logical=False) or 2))

    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda args: _run_single(*args), jobs))

    all_hist = pd.DataFrame([row for run in results for row in run])
    all_hist.to_csv(OUTPUT_DIR / "optimization_history.csv", index=False)

    summary = []
    locked = {}
    for model_name in HYBRID_MODELS:
        runs = [r for r in results if r[0]["model"] == model_name]
        for run in runs:
            end = run[-1].copy()
            end["convergence_iter"] = next(r["iteration"] for r in run if r["fitness"] == end["fitness"])
            summary.append(end)
        locked[model_name] = min(
            [r for r in summary if r["model"] == model_name],
            key=lambda r: (-r["cv_mean"], r["population"], r["cv_sd"], r["seconds"]),
        )

    (OUTPUT_DIR / "selected_hyperparameters.json").write_text(json.dumps(locked, indent=2), encoding="utf-8")

    for row in summary:
        name = row["model"]
        params = {k: row[k] for k in PARAM_KEYS}
        model = fit_fold(name, params, True, X, y, fold)
        row["selected"] = row["population"] == locked[name]["population"]
        if row["selected"]:
            joblib.dump(model, MODELS_DIR / f"{name}_pipeline.joblib")
        for split_name, mask in (("train", train), ("test", ~train)):
            m = compute_metrics(y[mask], model.predict(X[mask]), model.predict_proba(X[mask]))
            row.update({f"{split_name}_{k}": v for k, v in m.items()})

    pd.DataFrame(summary).to_csv(OUTPUT_DIR / "population_sensitivity.csv", index=False)
    print("Optimization finished. Results saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    freeze_support()
    main()
