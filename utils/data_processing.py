"""
utils/data_processing.py
--------------------------
Data loading, text cleaning, and feature engineering utilities.

Both the training pipeline and the Streamlit app share these functions
to guarantee consistent preprocessing.
"""

import re
import string
import pandas as pd

from preprocessing.preprocess import ALL_FEATURE_COLS


# ── Text cleaning ─────────────────────────────────────────────────────────────

def clean_text(text) -> str:
    """Lowercase, strip punctuation and extra whitespace."""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    text = str(text).lower()
    text = re.sub(r"[^\w\s]", " ", text)   # punctuation → space
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ── Target variable ────────────────────────────────────────────────────────────

def categorize_views(views: float) -> str:
    """Map raw view count to performance category."""
    if views < 10_000:
        return "Low"
    elif views <= 100_000:
        return "Medium"
    else:
        return "High"


# ── Keyword match (used at prediction time too) ───────────────────────────────

def keyword_match_score(title: str, tags: str) -> float:
    """Fraction of meaningful title words found in the tags string."""
    stops = {
        "the", "a", "an", "and", "or", "in", "of", "to", "for",
        "my", "is", "it", "its", "i", "how", "why", "what", "with",
    }
    title_words = {w.lower() for w in title.split()} - stops
    tag_words   = set(tags.lower().replace(",", " ").split())
    if not title_words:
        return 0.0
    return round(len(title_words & tag_words) / len(title_words), 3)


# ── Feature engineering ────────────────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build all derived columns that the model needs.

    Modifies df **in-place** and returns it for chaining.
    Columns added / overwritten:
      - text_combined
      - title_length, num_tags, keyword_match_score  (if not already present)
      - like_view_ratio, comment_view_ratio           (if not already present)
    """
    df = df.copy()

    # ── Combined text feature ─────────────────────────────────────────────
    df["text_combined"] = (
        df["title"].apply(clean_text)
        + " "
        + df.get("description", pd.Series([""] * len(df))).apply(clean_text)
        + " "
        + df["tags"].apply(clean_text)
    )

    # ── SEO features (compute if not provided) ────────────────────────────
    if "title_length" not in df.columns:
        df["title_length"] = df["title"].apply(lambda x: len(str(x)))

    if "num_tags" not in df.columns:
        df["num_tags"] = df["tags"].apply(
            lambda x: len(str(x).split(",")) if pd.notna(x) else 0
        )

    if "keyword_match_score" not in df.columns:
        df["keyword_match_score"] = df.apply(
            lambda r: keyword_match_score(str(r["title"]), str(r["tags"])), axis=1
        )

    # ── Engagement ratios (compute if not provided) ───────────────────────
    if "like_view_ratio" not in df.columns:
        df["like_view_ratio"] = df["avg_likes"] / (df["avg_views_hist"] + 1)

    if "comment_view_ratio" not in df.columns:
        df["comment_view_ratio"] = df["avg_comments"] / (df["avg_views_hist"] + 1)

    return df


# ── Main loader used by train_model.py ───────────────────────────────────────

def load_and_preprocess(filepath: str = "dataset/youtube_data.csv") -> pd.DataFrame:
    """
    Load the raw CSV, engineer features, and add the target label column.

    Returns a DataFrame ready for model training.
    """
    print(f"Loading data from '{filepath}'...")
    df = pd.read_csv(filepath)

    print("Engineering features...")
    df = engineer_features(df)

    print("Categorizing target (views → Low / Medium / High)...")
    df["category_label"] = df["views"].apply(categorize_views)

    # Validate that all required model columns are present
    missing = [c for c in ALL_FEATURE_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns after engineering: {missing}")

    print(f"  Dataset shape: {df.shape}")
    print(f"  Class distribution:\n{df['category_label'].value_counts().to_string()}")
    return df
