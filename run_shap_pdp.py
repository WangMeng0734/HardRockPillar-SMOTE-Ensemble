from config import HYBRID_MODELS, OUTPUT_DIR
from src.explainability import compute_constrained_pdp, compute_shap
from src.pipeline import load_dataset, load_pretrained


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    X, _, _, ids = load_dataset()
    model = load_pretrained(HYBRID_MODELS[0])
    compute_shap(model, X, ids, OUTPUT_DIR)
    compute_constrained_pdp(model, X, OUTPUT_DIR, grid_size=45)
    print("SHAP values and constrained 2D PDP grids saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
