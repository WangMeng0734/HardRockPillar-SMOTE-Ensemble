import numpy as np
import pandas as pd
import shap
from scipy.spatial import Delaunay
from scipy.special import softmax

from config import CLASS_NAMES, FEATURES, FEATURE_UNITS, PROB_COLS
from src.pipeline import verify_class_order

PDP_PAIRS = [(4, 3), (4, 2), (3, 2), (0, 1)]


def compute_shap(model, X, ids, out_dir):
    verify_class_order(model)
    z = model.named_steps["scaler"].transform(X)
    clf = model.named_steps["clf"]
    explainer = shap.TreeExplainer(clf, model_output="raw")
    sv = explainer.shap_values(z)
    if isinstance(sv, list):
        sv = np.stack(sv, axis=-1)

    raw = clf.predict(z, raw_score=True)
    base = np.asarray(explainer.expected_value).reshape(3)
    assert np.allclose(sv.sum(axis=1) + base, raw, atol=1e-6)
    assert np.allclose(softmax(raw, axis=1), model.predict_proba(X))

    rows = [
        {"class": cls, "feature": FEATURE_UNITS[j], "mean_abs_SHAP": float(np.abs(sv[:, j, i]).mean())}
        for i, cls in enumerate(CLASS_NAMES)
        for j in range(len(FEATURES))
    ]
    pd.DataFrame(rows).to_csv(out_dir / "shap_importance.csv", index=False)

    for i, cls in enumerate(CLASS_NAMES):
        frame = pd.DataFrame(X, columns=FEATURES)
        frame.insert(0, "id", ids)
        for j, feat in enumerate(FEATURES):
            frame[f"SHAP_{feat}"] = sv[:, j, i]
        frame.to_csv(out_dir / f"shap_{cls}.csv", index=False)

    return sv


def compute_constrained_pdp(model, X, out_dir, grid_size=45):
    verify_class_order(model)
    lo = X.min(axis=0)
    hi = X.max(axis=0)
    scale = np.sqrt(X[:, 0] * X[:, 1])
    rows = []

    for panel_idx, (i, j) in enumerate(PDP_PAIRS):
        hull = Delaunay(X[:, [i, j]])
        for y_val in np.linspace(lo[j], hi[j], grid_size):
            blocks = []
            coords = []
            for x_val in np.linspace(lo[i], hi[i], grid_size):
                if hull.find_simplex([x_val, y_val]) < 0:
                    continue
                z = X.copy()
                z[:, i] = x_val
                z[:, j] = y_val
                if j == 2:
                    z[:, 0] = scale * np.sqrt(y_val)
                    z[:, 1] = scale / np.sqrt(y_val)
                z[:, 2] = z[:, 0] / z[:, 1]
                valid = ((z[:, :3] >= lo[:3] - 1e-10) & (z[:, :3] <= hi[:3] + 1e-10)).all(axis=1)
                z = z[valid]
                if len(z) == 0:
                    continue
                blocks.append(z)
                coords.append((x_val, y_val, len(z)))

            if not blocks:
                continue
            proba = model.predict_proba(np.vstack(blocks))
            offset = 0
            for x_val, y_val, cnt in coords:
                mean_p = proba[offset : offset + cnt].mean(axis=0)
                offset += cnt
                rows.append(
                    {
                        "panel": panel_idx,
                        "x_feature": FEATURES[i],
                        "y_feature": FEATURES[j],
                        "x": x_val,
                        "y": y_val,
                        "n_samples": cnt,
                        **dict(zip(PROB_COLS, mean_p)),
                    }
                )

    df_pdp = pd.DataFrame(rows)
    df_pdp.to_csv(out_dir / "constrained_2d_pdp.csv", index=False)
    return df_pdp
