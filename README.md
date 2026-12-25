# Hard Rock Pillar Stability Prediction (TOC-LGBM & PLO-LGBM)

Code, dataset, and pretrained models for:

**Improving the Predictive Performance of Hard Rock Pillar Stability Using SMOTE-Based Ensemble Learning**

## Repository Structure

```text
.
├── config.py                     # Experiment settings and search bounds
├── requirements.txt              # Python package versions
├── data/
│   ├── hard_rock_pillar_dataset.xlsx
│   ├── hard_rock_pillar_dataset.csv
│   └── external_validation_cases.csv
├── models/
│   ├── TOC-LGBM_pipeline.joblib  # Pretrained TOC-LGBM pipeline
│   └── PLO-LGBM_pipeline.joblib  # Pretrained PLO-LGBM pipeline
├── optimizers/
│   ├── toc.py                    # Tornado Optimizer with Coriolis force (TOC)
│   └── plo.py                    # Polar Lights Optimization (PLO)
├── src/
│   ├── pipeline.py               # Data loading and within-fold SMOTE pipeline
│   ├── metrics.py                # Overall, macro, weighted, and OvR metrics
│   └── explainability.py         # TreeSHAP and geometrically constrained 2D PDP
├── train_optimize.py             # TOC-LGBM and PLO-LGBM hyperparameter optimization
├── train_baselines_ablation.py   # SMOTE ablation and baseline model comparison
├── run_shap_pdp.py               # TreeSHAP values and constrained 2D PDP grids
├── evaluate_external.py          # Evaluation on 8 external hard rock pillar cases
└── gui.py                        # Dual-model graphical user interface
```

## Dataset

`data/hard_rock_pillar_dataset.csv` (`.xlsx`) contains 295 hard rock pillar records (147 Stable, 59 Unstable, 89 Failed) with five input features:

- `w`: pillar width (m)
- `h`: pillar height (m)
- `w/h`: width-to-height ratio (-)
- `UCS`: intact rock uniaxial compressive strength (MPa)
- `Ps`: mean axial pillar stress (MPa)
- `Label` / `y`: stability class (`Stable = 0`, `Unstable = 1`, `Failed = 2`)
- `split_fold`: `0` for the independent test set (`n = 59`), `1`–`5` for the stratified five-fold cross-validation training folds (`n = 236`)

`data/external_validation_cases.csv` contains the 8 external hard rock pillar cases.

## Environment Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Run the pretrained models on the 8 external cases:

```bash
python evaluate_external.py
```

Launch the dual-model screening GUI:

```bash
python gui.py
```

Reproduce hyperparameter optimization, SMOTE ablation, baseline comparisons, and SHAP/PDP analysis:

```bash
python train_optimize.py
python train_baselines_ablation.py
python run_shap_pdp.py
```
