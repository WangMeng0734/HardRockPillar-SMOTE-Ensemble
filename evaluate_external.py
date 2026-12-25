import numpy as np
import pandas as pd

from config import DATA_DIR, FEATURES, HYBRID_MODELS, INV_LABEL_MAP, OUTPUT_DIR, PROB_COLS
from src.pipeline import load_pretrained


def evaluate_cases(models, df_cases):
    out = df_cases.copy()
    X = df_cases[FEATURES].to_numpy(dtype=float)
    for name, model in models.items():
        prob = model.predict_proba(X)
        out[name] = [INV_LABEL_MAP[int(v)] for v in model.predict(X)]
        for i, col in enumerate(PROB_COLS):
            out[f"{name}_{col}"] = prob[:, i]
        if "reference_state" in out.columns:
            out[f"{name}_correct"] = out[name] == out["reference_state"]
    out["agree"] = out[HYBRID_MODELS[0]] == out[HYBRID_MODELS[1]]
    out["screening"] = np.where(
        out["agree"],
        "Preliminary: " + out[HYBRID_MODELS[0]],
        "Disagreement: review field conditions",
    )
    return out


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df_cases = pd.read_csv(DATA_DIR / "external_validation_cases.csv")
    models = {name: load_pretrained(name) for name in HYBRID_MODELS}
    result = evaluate_cases(models, df_cases)
    result.to_csv(OUTPUT_DIR / "external_validation_results.csv", index=False)

    for name in HYBRID_MODELS:
        acc = result[f"{name}_correct"].mean()
        n_ok = int(result[f"{name}_correct"].sum())
        print(f"{name}: {n_ok}/{len(result)} ({acc:.2%})")
    print(result[["case_id", "reference_state", "TOC-LGBM", "PLO-LGBM", "screening"]].to_string(index=False))


if __name__ == "__main__":
    main()
