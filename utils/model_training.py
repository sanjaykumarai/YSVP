"""
utils/model_training.py
------------------------
Trains two classifiers (Logistic Regression baseline + Random Forest improved),
evaluates both, saves both pipelines to disk, and exposes a prediction helper.
"""

import os
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

from preprocessing.preprocess import build_preprocessor, ALL_FEATURE_COLS


# ── Training ──────────────────────────────────────────────────────────────────

def train_models(df: pd.DataFrame):
    """
    Trains Logistic Regression (baseline) and Random Forest (improved model).

    Args:
        df: Preprocessed DataFrame that already contains all feature columns
            and a 'category_label' target column.

    Returns:
        (lr_pipeline, rf_pipeline, X_test, y_test)
    """
    print("\nPreparing feature matrix and labels...")
    X = df[ALL_FEATURE_COLS]
    y = df["category_label"]

    # Stratified split ensures all three classes appear in train AND test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"  Train: {len(X_train)} samples  |  Test: {len(X_test)} samples")

    # ── Logistic Regression (baseline) ───────────────────────────────────
    print("\n[1/2] Training Logistic Regression (baseline)...")
    lr_pipeline = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier",   LogisticRegression(
            max_iter=1500,
            solver="lbfgs",
            C=1.0,
            random_state=42,
        )),
    ])
    lr_pipeline.fit(X_train, y_train)
    lr_pred = lr_pipeline.predict(X_test)

    # ── Random Forest (improved) ─────────────────────────────────────────
    print("[2/2] Training Random Forest (improved)...")
    rf_pipeline = Pipeline([
        ("preprocessor", build_preprocessor()),   # fresh (unfitted) instance
        ("classifier",   RandomForestClassifier(
            n_estimators=300,
            max_depth=25,
            min_samples_split=4,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )),
    ])
    rf_pipeline.fit(X_train, y_train)
    rf_pred = rf_pipeline.predict(X_test)

    # ── Evaluation ────────────────────────────────────────────────────────
    _print_evaluation("Logistic Regression", y_test, lr_pred)
    _print_evaluation("Random Forest", y_test, rf_pred)

    return lr_pipeline, rf_pipeline, X_test, y_test


def _print_evaluation(name: str, y_true, y_pred) -> None:
    acc = accuracy_score(y_true, y_pred)
    f1  = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    print(f"\n{'='*55}")
    print(f"  {name}")
    print(f"  Accuracy : {acc:.4f}    Weighted F1 : {f1:.4f}")
    print(f"{'='*55}")
    print(classification_report(y_true, y_pred, zero_division=0))
    print("Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred))


# ── Persistence ────────────────────────────────────────────────────────────────

def save_models(lr_pipeline, rf_pipeline, model_dir: str = "model") -> None:
    """Save both pipelines as .pkl files."""
    os.makedirs(model_dir, exist_ok=True)
    joblib.dump(lr_pipeline, os.path.join(model_dir, "lr_model.pkl"))
    joblib.dump(rf_pipeline, os.path.join(model_dir, "rf_model.pkl"))
    print(f"\n[OK] Models saved to '{model_dir}/'  (lr_model.pkl, rf_model.pkl)")


# ── Prediction helper (used by Streamlit app) ──────────────────────────────────

def predict(pipeline, input_dict: dict):
    """
    Predict success category for a single video.

    Args:
        pipeline:    A trained sklearn Pipeline.
        input_dict:  Dict containing ALL_FEATURE_COLS values.

    Returns:
        (predicted_label: str, class_probabilities: dict)
    """
    from utils.data_processing import clean_text, keyword_match_score

    # Build the text_combined feature
    text_combined = (
        clean_text(input_dict.get("title", ""))
        + " "
        + clean_text(input_dict.get("description", ""))
        + " "
        + clean_text(input_dict.get("tags", ""))
    )

    # Compute derived SEO features
    title      = input_dict.get("title", "")
    tags_str   = input_dict.get("tags", "")
    title_length        = len(str(title))
    num_tags            = len(str(tags_str).split(",")) if tags_str else 0
    kw_match            = keyword_match_score(str(title), str(tags_str))
    avg_views_hist      = input_dict.get("avg_views_hist", 1)
    like_view_ratio     = input_dict.get("avg_likes", 0) / max(avg_views_hist, 1)
    comment_view_ratio  = input_dict.get("avg_comments", 0) / max(avg_views_hist, 1)

    row = {
        "text_combined":        text_combined,
        "category":             input_dict.get("category", "Entertainment"),
        "upload_day":           input_dict.get("upload_day", "Monday"),
        "duration":             input_dict.get("duration", 600),
        "upload_hour":          input_dict.get("upload_hour", 12),
        "subscribers":          input_dict.get("subscribers", 1000),
        "channel_views":        input_dict.get("channel_views", 10000),
        "num_videos":           input_dict.get("num_videos", 10),
        "channel_age_days":     input_dict.get("channel_age_days", 365),
        "avg_likes":            input_dict.get("avg_likes", 50),
        "avg_comments":         input_dict.get("avg_comments", 5),
        "avg_views_hist":       avg_views_hist,
        "like_view_ratio":      round(like_view_ratio, 5),
        "comment_view_ratio":   round(comment_view_ratio, 5),
        "brightness_score":     input_dict.get("brightness_score", 0.5),
        "has_face":             int(input_dict.get("has_face", 0)),
        "has_text_thumbnail":   int(input_dict.get("has_text_thumbnail", 0)),
        "title_length":         title_length,
        "num_tags":             num_tags,
        "keyword_match_score":  kw_match,
        "is_trending":          int(input_dict.get("is_trending", 0)),
        "is_seasonal":          int(input_dict.get("is_seasonal", 0)),
    }

    input_df    = pd.DataFrame([row])
    prediction  = pipeline.predict(input_df)[0]
    proba       = pipeline.predict_proba(input_df)[0]
    classes     = pipeline.named_steps["classifier"].classes_

    return prediction, dict(zip(classes, proba))


# ── Feature importance helper ─────────────────────────────────────────────────

def get_feature_importances(rf_pipeline, top_n: int = 15) -> pd.DataFrame:
    """
    Extract feature importances from the Random Forest pipeline.

    Returns a DataFrame with columns ['feature', 'importance'] sorted descending.
    """
    try:
        preprocessor = rf_pipeline.named_steps["preprocessor"]
        clf          = rf_pipeline.named_steps["classifier"]

        tfidf_names = preprocessor.named_transformers_["text"].get_feature_names_out()
        cat_names   = preprocessor.named_transformers_["cat"].get_feature_names_out()
        from preprocessing.preprocess import NUMERIC_FEATURES
        num_names   = NUMERIC_FEATURES

        all_names = (
            [f"word: {n}" for n in tfidf_names]
            + list(cat_names)
            + list(num_names)
        )
        importances = clf.feature_importances_
        imp_df = (
            pd.DataFrame({"feature": all_names, "importance": importances})
            .sort_values("importance", ascending=False)
            .head(top_n)
            .reset_index(drop=True)
        )
        return imp_df
    except Exception:
        return pd.DataFrame()
