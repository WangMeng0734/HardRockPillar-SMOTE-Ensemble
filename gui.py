import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, TextBox

from config import FEATURES, FEATURE_UNITS, HYBRID_MODELS, PROB_COLS
from evaluate_external import evaluate_cases
from src.pipeline import load_pretrained

plt.rcParams.update({"font.family": "Times New Roman", "font.size": 12})


def launch_gui(models):
    fig = plt.figure(figsize=(11.7, 6.9), facecolor="#f3f6fa")
    fig.canvas.manager.set_window_title("Hard Rock Pillar Stability Assessment")
    ink = "#173454"

    def label(x, y, text, size=12, **kw):
        return fig.text(x, y, text, fontsize=size, color=ink, **kw)

    label(0.045, 0.915, "Hard-Rock Pillar Stability Assessment", 22, weight="bold")
    label(0.045, 0.854, "Preliminary screening using geometry, intact rock UCS, and average axial stress")

    boxes = []
    hints = ["Field survey", "Field survey", "Intact core lab test", "TAT or numerical model"]
    for i, feat_idx in enumerate([0, 1, 3, 4]):
        x = 0.05 + i * 0.236
        label(x, 0.752, FEATURE_UNITS[feat_idx], 15, weight="bold")
        label(x, 0.705, hints[i], 11)
        ax = fig.add_axes([x, 0.602, 0.194, 0.078])
        boxes.append(TextBox(ax, "", initial="", color="white", hovercolor="#edf4ff"))

    ratio_lbl = label(0.05, 0.505, "Calculated w/h (-)     --", 14)
    button = Button(fig.add_axes([0.748, 0.464, 0.202, 0.079]), "Predict", color="#c7e3ee", hovercolor="#9bc8db")

    for x, head in zip([0.05, 0.245, 0.45, 0.63, 0.82], ["Model", "Prediction", "Stable", "Unstable", "Failed"]):
        label(x, 0.372, head, 14, weight="bold")

    entries = []
    for k, name in enumerate(HYBRID_MODELS):
        y = 0.299 - k * 0.075
        label(0.05, y, name, 14)
        entries.append([label(x, y, "--", 14) for x in [0.245, 0.45, 0.63, 0.82]])

    decision_lbl = label(0.05, 0.123, "Enter four positive values and click Predict.", 15, weight="bold")
    label(0.05, 0.048, "For preliminary screening only. Confirm with field observations and engineering review.", 11)

    def on_predict(_event):
        try:
            w, h, ucs, ps = [float(b.text) for b in boxes]
            if not (np.isfinite([w, h, ucs, ps]).all() and min(w, h, ucs, ps) > 0):
                raise ValueError
            r = w / h
            ratio_lbl.set_text(f"Calculated w/h (-)     {r:.4f}")
            res = evaluate_cases(models, pd.DataFrame([[w, h, r, ucs, ps]], columns=FEATURES)).iloc[0]
            for k, name in enumerate(HYBRID_MODELS):
                entries[k][0].set_text(res[name])
                for cell, col in zip(entries[k][1:], PROB_COLS):
                    cell.set_text(f"{res[f'{name}_{col}']:.2%}")
            decision_lbl.set_text(res["screening"])
        except ValueError:
            decision_lbl.set_text("Invalid input: all four values must be positive finite numbers.")
            ratio_lbl.set_text("Calculated w/h (-)     --")
            for row in entries:
                for cell in row:
                    cell.set_text("--")
        fig.canvas.draw_idle()

    button.on_clicked(on_predict)
    fig._controls = (button, boxes, on_predict)
    plt.show()


if __name__ == "__main__":
    launch_gui({name: load_pretrained(name) for name in HYBRID_MODELS})
