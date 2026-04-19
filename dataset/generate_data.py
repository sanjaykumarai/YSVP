"""
dataset/generate_data.py
-------------------------
Generates a realistic synthetic YouTube dataset with all 30+ features.

Each record belongs to one of three tiers (High / Medium / Low) and the
feature values are designed to have genuine statistical correlations with
the target so classifiers can learn meaningful patterns.
"""

import os
import random
import numpy as np
import pandas as pd

# ── Reproducibility ─────────────────────────────────────────────────────────
random.seed(42)
np.random.seed(42)

# ── Constants ────────────────────────────────────────────────────────────────
CATEGORIES = [
    "Education", "Entertainment", "Tech", "Gaming",
    "Music", "News", "Sports", "Cooking", "Travel", "Fashion",
]
UPLOAD_DAYS = [
    "Monday", "Tuesday", "Wednesday", "Thursday",
    "Friday", "Saturday", "Sunday",
]

# Title / keyword templates per performance tier
HIGH_KEYWORDS = [
    "Python", "AI", "Machine Learning", "Productivity",
    "Life Hacks", "Wealth", "Success", "Coding", "React", "ChatGPT",
    "Data Science", "Deep Learning", "Passive Income", "Automation",
]
HIGH_TITLE_TEMPLATES = [
    "The Ultimate {kw} Guide 2024 — Everything You Need",
    "I Tried {kw} for 100 Days (Shocking Results!)",
    "10 {kw} Secrets NO ONE Talks About",
    "How to Master {kw} in 30 Days",
    "{kw} Tutorial: From Zero to Expert",
    "The Truth About {kw} (Insider Reveals All)",
    "Why {kw} Will Change Your Life Forever",
    "I Made $10K With {kw} — Here's Exactly How",
]

MEDIUM_KEYWORDS = [
    "Notion", "Figma", "Meditation", "Freelancing", "Design",
    "LinkedIn", "Investing", "Fitness", "Cooking", "Photography",
    "Blogging", "Side Hustle", "Budgeting", "Drawing",
]
MEDIUM_TITLE_TEMPLATES = [
    "{kw} Review: Is It Worth It in 2024?",
    "How I Use {kw} Daily — My Honest Experience",
    "{kw} for Beginners — Complete Walkthrough",
    "Testing 5 {kw} Methods — Which Works Best?",
    "My {kw} Journey After 30 Days",
    "{kw} Tips That Actually Work",
]

LOW_KEYWORDS = [
    "stuff", "things", "my life", "random", "daily",
    "update", "vlog", "test", "unboxing", "haul",
]
LOW_TITLE_TEMPLATES = [
    "My Day Vlog #{num}",
    "Random Video About {kw}",
    "Update on {kw} — Part {num}",
    "Just Testing {kw}",
    "Unboxing {kw} (Not Sponsored)",
    "Week #{num} — Daily Vlog",
]


# ── Helpers ──────────────────────────────────────────────────────────────────

def _make_tags(keywords: list, tier: str) -> str:
    """Build a realistic comma-separated tag string."""
    base = [kw.lower() for kw in keywords]
    if tier == "high":
        extras = random.sample(
            ["viral", "trending", "2024", "how to", "tutorial",
             "beginner", "advanced", "tips", "tricks", "secrets"], k=random.randint(5, 8)
        )
        return ",".join(list(dict.fromkeys(base + extras))[:random.randint(10, 15)])
    elif tier == "medium":
        extras = random.sample(
            ["review", "guide", "tutorial", "2024", "how to", "beginner", "tips"],
            k=random.randint(3, 5),
        )
        return ",".join(list(dict.fromkeys(base + extras))[:random.randint(5, 10)])
    else:
        generic = random.sample(
            ["vlog", "daily", "update", "video", "personal", "life", "random"],
            k=random.randint(2, 4),
        )
        return ",".join(generic)


def _keyword_match_score(title: str, tags: str) -> float:
    """Fraction of meaningful title words appearing in tags."""
    stops = {"the", "a", "an", "and", "or", "in", "of", "to", "for",
             "my", "is", "it", "its", "i", "how", "why", "what", "with"}
    title_words = {w.lower() for w in title.split()} - stops
    tag_words = set(tags.lower().replace(",", " ").split())
    if not title_words:
        return 0.0
    return round(len(title_words & tag_words) / len(title_words), 3)


# ── Per-tier record generator ─────────────────────────────────────────────────

def _record(tier: str) -> dict:
    """Generate one synthetic video record for the given tier."""

    if tier == "high":
        # ── Channel profile ──────────────────────────────────────────────
        subscribers     = int(np.clip(np.random.lognormal(12.5, 1.0), 50_000, 10_000_000))
        channel_views   = int(subscribers * random.uniform(60, 250))
        num_videos      = random.randint(50, 600)
        channel_age_days = random.randint(365, 4000)
        avg_views_hist  = int(subscribers * random.uniform(0.06, 0.35))
        avg_likes       = int(avg_views_hist * random.uniform(0.04, 0.10))
        avg_comments    = int(avg_views_hist * random.uniform(0.005, 0.020))

        # ── Content ──────────────────────────────────────────────────────
        kw      = random.choice(HIGH_KEYWORDS)
        kw2     = random.choice([k for k in HIGH_KEYWORDS if k != kw])
        title   = random.choice(HIGH_TITLE_TEMPLATES).format(kw=kw)
        tags    = _make_tags([kw, kw2] + random.sample(HIGH_KEYWORDS, 2), "high")
        desc    = (f"In this video I cover everything about {kw.lower()}. "
                   f"{title}. Subscribe for more weekly content!")

        # ── Upload signals ────────────────────────────────────────────────
        category    = random.choice(["Tech", "Education", "Entertainment", "Music"])
        duration    = random.randint(480, 1800)
        upload_hour = random.randint(14, 20)
        upload_day  = random.choice(["Wednesday", "Thursday", "Friday", "Saturday"])

        # ── Thumbnail ─────────────────────────────────────────────────────
        brightness_score  = round(random.uniform(0.55, 1.0), 2)
        has_face          = random.choices([1, 0], weights=[75, 25])[0]
        has_text_thumbnail = random.choices([1, 0], weights=[80, 20])[0]

        # ── External ──────────────────────────────────────────────────────
        is_trending = random.choices([1, 0], weights=[40, 60])[0]
        is_seasonal = random.choices([1, 0], weights=[30, 70])[0]

        # ── Target ────────────────────────────────────────────────────────
        views = int(np.clip(np.random.normal(280_000, 140_000), 100_001, 5_000_000))

    elif tier == "medium":
        subscribers     = int(np.clip(np.random.lognormal(10.3, 0.9), 3_000, 500_000))
        channel_views   = int(subscribers * random.uniform(30, 100))
        num_videos      = random.randint(15, 200)
        channel_age_days = random.randint(120, 2000)
        avg_views_hist  = int(subscribers * random.uniform(0.02, 0.10))
        avg_likes       = int(avg_views_hist * random.uniform(0.020, 0.055))
        avg_comments    = int(avg_views_hist * random.uniform(0.002, 0.010))

        kw    = random.choice(MEDIUM_KEYWORDS)
        title = random.choice(MEDIUM_TITLE_TEMPLATES).format(kw=kw, num=random.randint(1, 20))
        tags  = _make_tags([kw] + random.sample(MEDIUM_KEYWORDS, 1), "medium")
        desc  = (f"Today I'm sharing my experience with {kw.lower()}. "
                 f"Let me know what you think in the comments!")

        category    = random.choice(CATEGORIES)
        duration    = random.randint(300, 1500)
        upload_hour = random.randint(10, 22)
        upload_day  = random.choice(UPLOAD_DAYS)

        brightness_score  = round(random.uniform(0.30, 0.80), 2)
        has_face          = random.choices([1, 0], weights=[55, 45])[0]
        has_text_thumbnail = random.choices([1, 0], weights=[60, 40])[0]

        is_trending = random.choices([1, 0], weights=[15, 85])[0]
        is_seasonal = random.choices([1, 0], weights=[25, 75])[0]

        views = int(np.clip(np.random.normal(45_000, 22_000), 10_001, 99_999))

    else:  # low
        subscribers     = int(np.clip(np.random.lognormal(7.0, 1.1), 50, 15_000))
        channel_views   = int(subscribers * random.uniform(10, 50))
        num_videos      = random.randint(1, 60)
        channel_age_days = random.randint(10, 800)
        avg_views_hist  = int(subscribers * random.uniform(0.004, 0.04))
        avg_likes       = int(avg_views_hist * random.uniform(0.004, 0.025))
        avg_comments    = int(avg_views_hist * random.uniform(0.001, 0.006))

        kw    = random.choice(LOW_KEYWORDS)
        title = random.choice(LOW_TITLE_TEMPLATES).format(kw=kw, num=random.randint(1, 60))
        tags  = _make_tags([kw], "low")
        desc  = f"Just a quick video about {kw}. Hope you enjoy!"

        category    = random.choice(CATEGORIES)
        duration    = random.randint(45, 600)
        upload_hour = random.randint(0, 23)
        upload_day  = random.choice(UPLOAD_DAYS)

        brightness_score  = round(random.uniform(0.10, 0.55), 2)
        has_face          = random.choices([1, 0], weights=[30, 70])[0]
        has_text_thumbnail = random.choices([1, 0], weights=[28, 72])[0]

        is_trending = random.choices([1, 0], weights=[5, 95])[0]
        is_seasonal = random.choices([1, 0], weights=[12, 88])[0]

        views = int(np.clip(np.random.normal(2_500, 2_000), 50, 9_999))

    # ── Derived / SEO features (computed from actual content) ──────────────
    like_view_ratio    = round(avg_likes    / max(avg_views_hist, 1), 5)
    comment_view_ratio = round(avg_comments / max(avg_views_hist, 1), 5)
    title_length       = len(title)
    num_tags           = len(tags.split(","))
    keyword_match_score = _keyword_match_score(title, tags)

    return {
        # Raw text (used to build text_combined later)
        "title":       title,
        "description": desc,
        "tags":        tags,
        # Video metadata
        "duration":    duration,
        "category":    category,
        "upload_hour": upload_hour,
        "upload_day":  upload_day,
        # Channel
        "subscribers":      subscribers,
        "channel_views":    channel_views,
        "num_videos":       num_videos,
        "channel_age_days": channel_age_days,
        # Engagement (historical averages)
        "avg_likes":            avg_likes,
        "avg_comments":         avg_comments,
        "avg_views_hist":       avg_views_hist,
        "like_view_ratio":      like_view_ratio,
        "comment_view_ratio":   comment_view_ratio,
        # Thumbnail
        "brightness_score":    brightness_score,
        "has_face":            has_face,
        "has_text_thumbnail":  has_text_thumbnail,
        # SEO
        "title_length":         title_length,
        "num_tags":             num_tags,
        "keyword_match_score":  keyword_match_score,
        # External
        "is_trending": is_trending,
        "is_seasonal": is_seasonal,
        # Target
        "views": views,
    }


# ── Public API ────────────────────────────────────────────────────────────────

def generate_youtube_data(num_samples: int = 6000,
                           output_path: str = "dataset/youtube_data.csv") -> pd.DataFrame:
    """
    Generate a balanced synthetic YouTube video dataset and save it as CSV.

    Args:
        num_samples:  Total records to generate (split equally across 3 tiers).
        output_path:  Where to write the CSV file.

    Returns:
        The generated DataFrame.
    """
    print(f"Generating synthetic YouTube dataset ({num_samples} records)...")

    per_tier = num_samples // 3
    records = (
        [_record("high")   for _ in range(per_tier)]
        + [_record("medium") for _ in range(per_tier)]
        + [_record("low")    for _ in range(num_samples - 2 * per_tier)]
    )
    random.shuffle(records)

    df = pd.DataFrame(records)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    df.to_csv(output_path, index=False)

    high   = (df["views"] >  100_000).sum()
    medium = ((df["views"] >= 10_000) & (df["views"] <= 100_000)).sum()
    low    = (df["views"] <  10_000).sum()
    print(f"  Saved -> '{output_path}'")
    print(f"  Class split  High={high}  Medium={medium}  Low={low}")
    return df


if __name__ == "__main__":
    generate_youtube_data()
