import numpy as np
from sklearn.metrics import (
    accuracy_score,
    auc,
    cohen_kappa_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)

from config import CLASS_NAMES


def compute_metrics(y_true, y_pred, prob):
    out = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Kappa": cohen_kappa_score(y_true, y_pred),
        "Macro_AUC": roc_auc_score(y_true, prob, multi_class="ovr", average="macro", labels=[0, 1, 2]),
    }
    for avg in ("macro", "weighted"):
        p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average=avg, zero_division=0)
        out[f"{avg}_P"] = p
        out[f"{avg}_R"] = r
        out[f"{avg}_F1"] = f1

    p_cls, r_cls, f1_cls, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2], zero_division=0
    )
    out["Unstable_P"] = p_cls[1]
    out["Unstable_R"] = r_cls[1]
    out["Unstable_F1"] = f1_cls[1]
    return out


def compute_class_details(model_name, y_true, y_pred, prob):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    p_cls, r_cls, f1_cls, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2], zero_division=0
    )
    per_class = []
    cm_rows = []
    roc_rows = []
    for i, cls in enumerate(CLASS_NAMES):
        fpr, tpr, _ = roc_curve(y_true == i, prob[:, i])
        per_class.append(
            {
                "model": model_name,
                "class": cls,
                "Precision": p_cls[i],
                "Recall": r_cls[i],
                "F1": f1_cls[i],
                "Support": int(sup[i]),
                "AUC": auc(fpr, tpr),
            }
        )
        cm_rows.append({"model": model_name, "truth": cls, **dict(zip(CLASS_NAMES, cm[i]))})
        roc_rows.extend({"model": model_name, "class": cls, "FPR": x, "TPR": t} for x, t in zip(fpr, tpr))
    return per_class, cm_rows, roc_rows
