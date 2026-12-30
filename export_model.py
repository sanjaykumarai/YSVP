"""
export_model.py
---------------
Export the trained scikit-learn pipelines (model/rf_model.pkl and
model/lr_model.pkl) to a compact JSON bundle (model/model_weights.json) so the
pure HTML/CSS/JavaScript frontend can run exact inference natively in the
browser (including on static hosts like GitHub Pages).

Run from the project root:
    python export_model.py
"""

import json
import os
import sys
import joblib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from preprocessing.preprocess import NUMERIC_FEATURES
from utils.model_training import get_feature_importances


def _round_list(vals, decimals: int = 7) -> list[float]:
    return [round(float(v), decimals) for v in vals]


def export_models_to_json(
    rf_path: str = "model/rf_model.pkl",
    lr_path: str = "model/lr_model.pkl",
    output_path: str = "model/model_weights.json",
) -> str:
    """Load trained RF & LR pipelines and serialize weights/trees to JSON."""
    if not os.path.exists(rf_path) or not os.path.exists(lr_path):
        raise FileNotFoundError(
            "Trained models not found. Run 'python train_model.py' first."
        )

    rf_pipeline = joblib.load(rf_path)
    lr_pipeline = joblib.load(lr_path)

    preprocessor = rf_pipeline.named_steps["preprocessor"]
    rf_clf = rf_pipeline.named_steps["classifier"]
    lr_clf = lr_pipeline.named_steps["classifier"]

    text_vec = preprocessor.named_transformers_["text"]
    cat_enc = preprocessor.named_transformers_["cat"]
    num_scaler = preprocessor.named_transformers_["num"]

    # Export TF-IDF vocabulary & IDF weights (exact feature order 0..V-1)
    vocab = {str(term): int(idx) for term, idx in text_vec.vocabulary_.items()}
    idf = _round_list(text_vec.idf_, decimals=7)
    stop_words = sorted(str(w) for w in text_vec.get_stop_words())

    # Export Random Forest decision trees with normalized leaf probabilities
    trees = []
    for est in rf_clf.estimators_:
        t = est.tree_
        left = [int(x) for x in t.children_left]
        right = [int(x) for x in t.children_right]
        feature = [int(x) for x in t.feature]
        threshold = [round(float(x), 7) if left[i] != -1 else 0 for i, x in enumerate(t.threshold)]

        leaf_probs = {}
        for i in range(t.node_count):
            if left[i] == -1:
                counts = t.value[i][0]
                total = float(counts.sum()) or 1.0
                leaf_probs[str(i)] = _round_list(counts / total, decimals=6)

        trees.append({
            "l": left,
            "r": right,
            "f": feature,
            "t": threshold,
            "p": leaf_probs,
        })

    # Export top feature importances for visualization
    imp_df = get_feature_importances(rf_pipeline, top_n=15)
    feature_importances = [
        {"feature": str(row["feature"]), "importance": round(float(row["importance"]), 6)}
        for _, row in imp_df.iterrows()
    ]

    payload = {
        "version": 1,
        "tfidf": {
            "vocab": vocab,
            "idf": idf,
            "stopWords": stop_words,
        },
        "cat": {
            "categories": [[str(c) for c in cats] for cats in cat_enc.categories_],
        },
        "num": {
            "features": list(NUMERIC_FEATURES),
            "mean": _round_list(num_scaler.mean_, decimals=7),
            "scale": _round_list(num_scaler.scale_, decimals=7),
        },
        "rf": {
            "classes": [str(c) for c in rf_clf.classes_],
            "trees": trees,
        },
        "lr": {
            "classes": [str(c) for c in lr_clf.classes_],
            "coef": [_round_list(row, decimals=7) for row in lr_clf.coef_],
            "intercept": _round_list(lr_clf.intercept_, decimals=7),
        },
        "featureImportances": feature_importances,
    }

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))

    js_path = os.path.splitext(output_path)[0] + ".js"
    with open(js_path, "w", encoding="utf-8") as f:
        f.write("window.__YVSP_WEIGHTS__=")
        json.dump(payload, f, separators=(",", ":"))
        f.write(";\n")

    size_kb = os.path.getsize(output_path) / 1024.0
    print(f"[OK] Exported browser model weights to '{output_path}' and '{js_path}' ({size_kb:.1f} KB)")
    return output_path


if __name__ == "__main__":
    export_models_to_json()
