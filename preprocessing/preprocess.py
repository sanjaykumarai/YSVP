"""
preprocessing/preprocess.py
----------------------------
Defines the shared ColumnTransformer that preprocesses ALL feature types:
  - TF-IDF  → combined text (title + description + tags)
  - OneHot  → categorical (video category, upload day)
  - Scaler  → all numeric / binary features

This module is imported by both the training script and the Streamlit app
so that the exact same transformations are applied everywhere.
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

# ── Column name constants (single source of truth) ─────────────────────────

TEXT_FEATURE = "text_combined"          # pre-built combined text column

CATEGORICAL_FEATURES = [
    "category",     # video category (Education, Tech, etc.)
    "upload_day",   # day of the week
]

NUMERIC_FEATURES = [
    # Video metadata
    "duration",
    "upload_hour",
    # Channel stats
    "subscribers",
    "channel_views",
    "num_videos",
    "channel_age_days",
    # Historical engagement
    "avg_likes",
    "avg_comments",
    "avg_views_hist",
    "like_view_ratio",
    "comment_view_ratio",
    # Thumbnail signals
    "brightness_score",
    "has_face",
    "has_text_thumbnail",
    # SEO signals
    "title_length",
    "num_tags",
    "keyword_match_score",
    # External factors
    "is_trending",
    "is_seasonal",
]

ALL_FEATURE_COLS = [TEXT_FEATURE] + CATEGORICAL_FEATURES + NUMERIC_FEATURES


def build_preprocessor():
    """
    Returns a fresh ColumnTransformer instance.
    Call this once per pipeline so each pipeline gets its own fitted transformer.
    """
    return ColumnTransformer(
        transformers=[
            (
                "text",
                TfidfVectorizer(
                    max_features=3000,
                    stop_words="english",
                    ngram_range=(1, 2),     # unigrams + bigrams
                    sublinear_tf=True,      # log-scaled TF for better balance
                ),
                TEXT_FEATURE,
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
            (
                "num",
                StandardScaler(),
                NUMERIC_FEATURES,
            ),
        ],
        remainder="drop",   # drop any extra columns silently
    )
