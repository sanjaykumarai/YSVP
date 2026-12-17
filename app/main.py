"""
app/main.py
-----------
Streamlit frontend for the YouTube Video Success Predictor.

Features:
  - Organised input sections (Content · Video · Thumbnail & SEO · External)
  - Real-time SEO metric computation
  - Prediction with confidence scores
  - Feature importance chart
  - Actionable insights panel
  - Title optimisation + tag recommendations
"""

import html
import os
import sys
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── Path setup (works whether launched from project root or app/) ─────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import streamlit as st
from utils.model_training import predict, get_feature_importances
from utils.data_processing import keyword_match_score

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="YouTube Video Success Predictor",
    page_icon=":material/analytics:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Palette Constants (Modern Creator Studio) ─────────────────────────────────
BG_APP = "#0F0F13"
BG_SURFACE = "#18181F"
BORDER_SUBTLE = "#2A2A35"
ACCENT_PRIMARY = "#FF3B47"
ACCENT_GOOD = "#22C55E"
ACCENT_WARN = "#F59E0B"
TEXT_PRIMARY = "#F4F4F5"
TEXT_MUTED = "#A1A1AA"

# ── Theming / Custom CSS ──────────────────────────────────────────────────────
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {{
    --bg-app: {BG_APP};
    --bg-surface: {BG_SURFACE};
    --border-subtle: {BORDER_SUBTLE};
    --accent-primary: {ACCENT_PRIMARY};
    --accent-good: {ACCENT_GOOD};
    --accent-warn: {ACCENT_WARN};
    --text-primary: {TEXT_PRIMARY};
    --text-muted: {TEXT_MUTED};
}}

html, body, [class*="css"] {{
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    color: var(--text-primary);
}}

.stApp {{
    background-color: var(--bg-app);
}}

/* Tighten main container top spacing so tabs sit above the fold */
.main .block-container {{
    padding-top: 1.5rem;
    padding-bottom: 2.5rem;
    max-width: 1280px;
}}

/* Sidebar surface & borders */
[data-testid="stSidebar"] {{
    background-color: var(--bg-surface);
    border-right: 1px solid var(--border-subtle);
}}
[data-testid="stSidebar"] .block-container {{
    padding-top: 1.25rem;
}}
.sidebar-section-title {{
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--text-muted);
    margin: 0 0 2px 0;
}}
.sidebar-section-sub {{
    font-size: 0.78rem;
    color: var(--text-muted);
    margin: 0 0 10px 0;
}}

/* Sidebar read-only computed metric cards */
.sidebar-metric-card {{
    background: var(--bg-app);
    border: 1px solid var(--border-subtle);
    border-radius: 10px;
    padding: 10px 12px;
    margin-top: 4px;
}}
.sidebar-metric-label {{
    font-size: 0.68rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--text-muted);
    margin-bottom: 4px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}}
.sidebar-metric-value {{
    font-size: 1.15rem;
    font-weight: 700;
    color: var(--text-primary);
    font-variant-numeric: tabular-nums;
    line-height: 1.2;
}}
.sidebar-metric-tag {{
    font-size: 0.65rem;
    color: var(--text-muted);
    margin-top: 3px;
}}

/* Compact horizontal SaaS Hero Header */
.hero-card {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-left: 4px solid var(--accent-primary);
    border-radius: 12px;
    padding: 14px 20px;
    margin-bottom: 18px;
}}
.hero-left {{
    display: flex;
    flex-direction: column;
    gap: 4px;
}}
.hero-badge {{
    display: inline-flex;
    align-items: center;
    width: fit-content;
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--accent-primary);
    background: rgba(255, 59, 71, 0.12);
    border: 1px solid rgba(255, 59, 71, 0.30);
    border-radius: 999px;
    padding: 2px 9px;
}}
.hero-title {{
    color: var(--text-primary);
    font-size: 1.45rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    margin: 0;
    line-height: 1.25;
}}
.hero-subtitle {{
    color: var(--text-muted);
    font-size: 0.88rem;
    margin: 0;
}}
.hero-meta {{
    text-align: right;
    white-space: nowrap;
}}
.hero-meta-label {{
    font-size: 0.68rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: var(--text-muted);
}}
.hero-meta-val {{
    font-size: 0.85rem;
    font-weight: 600;
    color: var(--text-primary);
}}

/* Section headers */
.section-header {{
    font-size: 0.78rem;
    font-weight: 700;
    color: var(--text-muted);
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin: 4px 0 12px 0;
}}

/* Tabs styling */
.stTabs [data-baseweb="tab-list"] {{
    gap: 6px;
    border-bottom: 1px solid var(--border-subtle);
    padding-bottom: 0;
}}
.stTabs [data-baseweb="tab"] {{
    background-color: transparent;
    border-radius: 8px 8px 0 0;
    padding: 8px 14px;
    color: var(--text-muted);
    font-weight: 600;
    font-size: 0.9rem;
}}
.stTabs [aria-selected="true"] {{
    color: var(--text-primary) !important;
    background-color: rgba(255, 59, 71, 0.08);
}}
.stTabs [data-baseweb="tab-highlight"] {{
    background-color: var(--accent-primary) !important;
    height: 2px !important;
}}

/* Input widgets surface polish */
[data-baseweb="input"] > div,
[data-baseweb="textarea"] > div,
[data-baseweb="select"] > div {{
    background-color: var(--bg-surface) !important;
    border-color: var(--border-subtle) !important;
    border-radius: 8px !important;
}}

/* Bordered Streamlit containers (charts) */
[data-testid="stVerticalBlockBorderWrapper"] {{
    background-color: var(--bg-surface);
    border: 1px solid var(--border-subtle) !important;
    border-radius: 12px !important;
}}

/* Live SEO Preview Card */
.seo-card {{
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    padding: 16px;
}}
.seo-card-header {{
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--text-muted);
    margin-bottom: 12px;
}}
.seo-metric-row {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    background: var(--bg-app);
    border: 1px solid var(--border-subtle);
    border-radius: 8px;
    padding: 9px 12px;
    margin-bottom: 8px;
    white-space: nowrap;
}}
.seo-metric-left {{
    display: flex;
    flex-direction: column;
    min-width: 0;
}}
.seo-metric-name {{
    font-size: 0.72rem;
    color: var(--text-muted);
    font-weight: 500;
}}
.seo-metric-val {{
    font-size: 0.92rem;
    color: var(--text-primary);
    font-weight: 700;
    font-variant-numeric: tabular-nums;
}}
.status-pill {{
    display: inline-flex;
    align-items: center;
    font-size: 0.72rem;
    font-weight: 700;
    padding: 3px 9px;
    border-radius: 999px;
    white-space: nowrap;
    flex-shrink: 0;
}}
.status-good {{
    color: var(--accent-good);
    background: rgba(34, 197, 94, 0.12);
    border: 1px solid rgba(34, 197, 94, 0.35);
}}
.status-warn {{
    color: var(--accent-warn);
    background: rgba(245, 158, 11, 0.12);
    border: 1px solid rgba(245, 158, 11, 0.35);
}}
.seo-divider {{
    border: 0;
    border-top: 1px solid var(--border-subtle);
    margin: 12px 0;
}}
.pw-wrap {{
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
}}
.pw-chip {{
    display: inline-flex;
    align-items: center;
    gap: 4px;
    font-size: 0.75rem;
    font-weight: 600;
    padding: 4px 9px;
    border-radius: 999px;
    white-space: nowrap;
}}
.pw-chip-active {{
    color: var(--accent-good);
    background: rgba(34, 197, 94, 0.12);
    border: 1px solid rgba(34, 197, 94, 0.35);
}}
.pw-chip-idle {{
    color: var(--text-muted);
    background: var(--bg-app);
    border: 1px solid var(--border-subtle);
}}

/* Primary CTA button */
div.stButton > button,
[data-testid="stBaseButton-primary"],
[data-testid="stBaseButton-secondary"] {{
    background: var(--accent-primary) !important;
    color: #FFFFFF !important;
    font-weight: 700 !important;
    font-size: 0.98rem !important;
    letter-spacing: 0.01em;
    border: 1px solid var(--accent-primary) !important;
    border-radius: 10px !important;
    padding: 13px 20px !important;
    width: 100%;
    transition: background-color 0.15s ease, transform 0.12s ease, box-shadow 0.15s ease;
    box-shadow: 0 4px 14px rgba(255, 59, 71, 0.24);
}}
div.stButton > button:hover,
[data-testid="stBaseButton-primary"]:hover,
[data-testid="stBaseButton-secondary"]:hover {{
    background: #E12D39 !important;
    border-color: #E12D39 !important;
    transform: translateY(-1px);
    box-shadow: 0 6px 18px rgba(255, 59, 71, 0.32);
}}
div.stButton > button:active {{
    transform: translateY(0);
}}

/* Results KPI Strip */
.kpi-card {{
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    padding: 16px 18px;
    height: 100%;
}}
.kpi-label {{
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    color: var(--text-muted);
    margin-bottom: 6px;
}}
.kpi-value {{
    font-size: 1.5rem;
    font-weight: 800;
    line-height: 1.2;
    font-variant-numeric: tabular-nums;
    margin-bottom: 6px;
}}
.kpi-sub {{
    font-size: 0.80rem;
    color: var(--text-muted);
}}
.kpi-tier-high {{ color: var(--accent-good); }}
.kpi-tier-medium {{ color: var(--accent-warn); }}
.kpi-tier-low {{ color: var(--accent-primary); }}

/* Actionable Insights rows */
.insight-row {{
    display: flex;
    align-items: center;
    gap: 12px;
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-left-width: 3px;
    border-radius: 8px;
    padding: 10px 14px;
    margin-bottom: 8px;
    font-size: 0.88rem;
    color: var(--text-primary);
}}
.insight-good {{ border-left-color: var(--accent-good); }}
.insight-warn {{ border-left-color: var(--accent-warn); }}
.insight-badge {{
    font-size: 0.66rem;
    font-weight: 700;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    padding: 2px 8px;
    border-radius: 999px;
    white-space: nowrap;
    flex-shrink: 0;
}}
.badge-good {{
    color: var(--accent-good);
    background: rgba(34, 197, 94, 0.12);
    border: 1px solid rgba(34, 197, 94, 0.30);
}}
.badge-warn {{
    color: var(--accent-warn);
    background: rgba(245, 158, 11, 0.12);
    border: 1px solid rgba(245, 158, 11, 0.30);
}}

/* Recommended Tag & Power-Word Pill Chips */
.suggest-card {{
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    padding: 16px;
}}
.pill-group {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 8px;
}}
.tag-pill {{
    display: inline-flex;
    align-items: center;
    gap: 5px;
    background: var(--bg-app);
    color: var(--text-primary);
    border: 1px solid var(--border-subtle);
    border-radius: 999px;
    padding: 5px 12px;
    font-size: 0.80rem;
    font-weight: 500;
    cursor: pointer;
    transition: border-color 0.15s ease, background-color 0.15s ease;
}}
.tag-pill:hover {{
    border-color: var(--accent-primary);
    background: rgba(255, 59, 71, 0.08);
}}
.tag-pill-plus {{
    color: var(--accent-primary);
    font-weight: 700;
}}
</style>
""", unsafe_allow_html=True)

# ── Model loading ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    rf_path = os.path.join(ROOT, "model", "rf_model.pkl")
    lr_path = os.path.join(ROOT, "model", "lr_model.pkl")
    rf = joblib.load(rf_path) if os.path.exists(rf_path) else None
    lr = joblib.load(lr_path) if os.path.exists(lr_path) else None
    return rf, lr

rf_model, lr_model = load_models()

# ── Helper constants ──────────────────────────────────────────────────────────
CATEGORIES = ["Education", "Entertainment", "Tech", "Gaming",
              "Music", "News", "Sports", "Cooking", "Travel", "Fashion"]
UPLOAD_DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday",
               "Friday", "Saturday", "Sunday"]

HIGH_POWER_WORDS = [
    "tutorial", "ultimate", "how to", "complete guide", "viral", "trending",
    "secrets", "tips & tricks", "python", "ai", "machine learning",
    "step by step", "beginners", "masterclass", "deep dive",
]
RECOMMENDED_TAGS = [
    "tutorial", "2024", "how to", "trending", "viral", "beginner",
    "advanced", "tips", "tricks", "guide", "learn", "free", "best",
]

# ── Compact Hero Header ───────────────────────────────────────────────────────
st.markdown("""
<div class="hero-card">
  <div class="hero-left">
    <span class="hero-badge">Creator Studio · ML Predictor</span>
    <h1 class="hero-title">YouTube Video Success Predictor</h1>
    <p class="hero-subtitle">Forecast pre-publish performance tier and optimise metadata, SEO, and upload timing.</p>
  </div>
  <div class="hero-meta">
    <div class="hero-meta-label">Primary Engine</div>
    <div class="hero-meta-val">Random Forest + LR Baseline</div>
  </div>
</div>
""", unsafe_allow_html=True)

# ── Guard: models must be trained ────────────────────────────────────────────
if rf_model is None:
    st.error(
        "**Model not found.** Please run `python train_model.py` in the project "
        "root first to generate and train the models.",
        icon=":material/error:",
    )
    st.stop()

# ═══════════════════════════════════════════════════════════════════════════════
# SIDEBAR — Channel & Historical Engagement
# ═══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown('<p class="sidebar-section-title">Channel Profile</p>', unsafe_allow_html=True)
    st.markdown('<p class="sidebar-section-sub">Current baseline metrics for your channel.</p>', unsafe_allow_html=True)

    subscribers = st.number_input("Subscribers", min_value=0, value=5_000, step=500)
    channel_views = st.number_input("Total Channel Views", min_value=0, value=200_000, step=5_000)
    num_videos = st.number_input("Videos Published", min_value=1, value=30, step=1)
    channel_age_days = st.number_input("Channel Age (days)", min_value=1, value=365, step=30)

    st.divider()
    st.markdown('<p class="sidebar-section-title">Historical Engagement</p>', unsafe_allow_html=True)
    st.markdown('<p class="sidebar-section-sub">Averages across your last 10–20 uploads.</p>', unsafe_allow_html=True)

    avg_views_hist = st.number_input("Avg Views / video", min_value=0, value=3_000, step=100)
    avg_likes = st.number_input("Avg Likes / video", min_value=0, value=120, step=10)
    avg_comments = st.number_input("Avg Comments / video", min_value=0, value=15, step=5)

    # Compute and display read-only engagement ratio cards in a 2-column row
    lvr = round(avg_likes / max(avg_views_hist, 1), 4)
    cvr = round(avg_comments / max(avg_views_hist, 1), 4)

    s_col1, s_col2 = st.columns(2)
    with s_col1:
        st.markdown(f"""
        <div class="sidebar-metric-card">
          <div class="sidebar-metric-label" title="Like-to-View Ratio">Like-to-View</div>
          <div class="sidebar-metric-value">{lvr:.4f}</div>
          <div class="sidebar-metric-tag">{lvr * 100:.2f}% rate</div>
        </div>
        """, unsafe_allow_html=True)
    with s_col2:
        st.markdown(f"""
        <div class="sidebar-metric-card">
          <div class="sidebar-metric-label" title="Comment-to-View Ratio">Comment-to-View</div>
          <div class="sidebar-metric-value">{cvr:.4f}</div>
          <div class="sidebar-metric-tag">{cvr * 100:.2f}% rate</div>
        </div>
        """, unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# MAIN — Tabs for different input groups
# ═══════════════════════════════════════════════════════════════════════════════
tab_content, tab_video, tab_thumb, tab_external = st.tabs([
    ":material/edit_note: Content",
    ":material/movie: Video Info",
    ":material/image: Thumbnail & SEO",
    ":material/trending_up: External Factors",
])

# ── Tab 1: Content ────────────────────────────────────────────────────────────
with tab_content:
    st.markdown('<p class="section-header">Content Details</p>', unsafe_allow_html=True)
    c1, c2 = st.columns([1.85, 1.15], gap="large")
    with c1:
        title = st.text_input(
            "Video Title",
            value="How to Build an AI App in 30 Days — Complete Guide",
            help="Aim for 50–70 characters for best CTR.",
        )
        description = st.text_area(
            "Description",
            value="In this video I walk through everything you need to build a full AI-powered application from scratch. Subscribe for weekly uploads!",
            height=115,
            help="Richer descriptions improve search ranking.",
        )
        tags_raw = st.text_input(
            "Tags (comma-separated)",
            value="ai, tutorial, how to, machine learning, python, beginner, guide, 2024",
            help="Use 10–15 targeted tags that match your title keywords.",
        )
    with c2:
        # Real-time computed SEO metrics
        tlen = len(title)
        ntags = len([t for t in tags_raw.split(",") if t.strip()])
        kwm = keyword_match_score(title, tags_raw)

        tlen_good = 40 <= tlen <= 80
        tags_good = ntags >= 10
        kwm_good = kwm >= 0.4

        tlen_pill = '<span class="status-pill status-good">Good</span>' if tlen_good else '<span class="status-pill status-warn">Needs work</span>'
        tags_pill = '<span class="status-pill status-good">Good</span>' if tags_good else '<span class="status-pill status-warn">Needs work</span>'
        kwm_pill = '<span class="status-pill status-good">Good</span>' if kwm_good else '<span class="status-pill status-warn">Needs work</span>'

        pw_chips_html = "".join(
            f'<span class="pw-chip {"pw-chip-active" if pw.lower() in title.lower() else "pw-chip-idle"}">'
            f'{"✓" if pw.lower() in title.lower() else "+"} {html.escape(pw)}</span>'
            for pw in HIGH_POWER_WORDS[:7]
        )

        st.markdown(f"""
        <div class="seo-card">
          <div class="seo-card-header">Live SEO Preview</div>
          <div class="seo-metric-row">
            <div class="seo-metric-left">
              <span class="seo-metric-name">Title Length</span>
              <span class="seo-metric-val">{tlen} / 60 chars</span>
            </div>
            {tlen_pill}
          </div>
          <div class="seo-metric-row">
            <div class="seo-metric-left">
              <span class="seo-metric-name">Tags Count</span>
              <span class="seo-metric-val">{ntags} tags</span>
            </div>
            {tags_pill}
          </div>
          <div class="seo-metric-row">
            <div class="seo-metric-left">
              <span class="seo-metric-name">Keyword Match</span>
              <span class="seo-metric-val">{kwm:.0%}</span>
            </div>
            {kwm_pill}
          </div>
          <hr class="seo-divider" />
          <div class="seo-card-header" style="margin-bottom:8px;">Top Power Words</div>
          <div class="pw-wrap">{pw_chips_html}</div>
        </div>
        """, unsafe_allow_html=True)

# ── Tab 2: Video Info ─────────────────────────────────────────────────────────
with tab_video:
    st.markdown('<p class="section-header">Video Metadata</p>', unsafe_allow_html=True)
    v1, v2 = st.columns(2, gap="large")
    with v1:
        category = st.selectbox("Category", CATEGORIES, index=0)
        dur_min = st.slider("Duration (minutes)", 1, 90, 12)
        duration = dur_min * 60
    with v2:
        upload_day = st.selectbox("Upload Day", UPLOAD_DAYS, index=3)
        upload_hour = st.slider(
            "Upload Hour (24h)", 0, 23, 16,
            help="14:00–20:00 (2PM–8PM) is typically peak engagement time.",
        )
    st.caption(f"Selected upload slot: **{upload_day}** at **{upload_hour:02d}:00**")

# ── Tab 3: Thumbnail & SEO ────────────────────────────────────────────────────
with tab_thumb:
    st.markdown('<p class="section-header">Thumbnail Signals</p>', unsafe_allow_html=True)
    t1, t2, t3 = st.columns(3, gap="large")
    with t1:
        brightness_score = st.slider(
            "Brightness Score", 0.0, 1.0, 0.70, 0.01,
            help="0 = Very dark  |  1 = Very bright",
        )
    with t2:
        has_face = int(st.checkbox(
            "Human face in thumbnail", value=True,
            help="Thumbnails with faces get ~35% higher CTR",
        ))
    with t3:
        has_text_thumbnail = int(st.checkbox(
            "Text overlay on thumbnail", value=True,
            help="Bold text on thumbnails boosts click-through",
        ))

# ── Tab 4: External Factors ───────────────────────────────────────────────────
with tab_external:
    st.markdown('<p class="section-header">External / Contextual Signals</p>', unsafe_allow_html=True)
    e1, e2 = st.columns(2, gap="large")
    with e1:
        is_trending = int(st.checkbox(
            "Trending topic", value=False,
            help="Topics currently trending on YouTube / social media",
        ))
    with e2:
        is_seasonal = int(st.checkbox(
            "Seasonal relevance", value=False,
            help="Video tied to a holiday, season, or recurring event",
        ))

# ═══════════════════════════════════════════════════════════════════════════════
# PREDICT BUTTON
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("<div style='height: 12px'></div>", unsafe_allow_html=True)
predict_clicked = st.button(
    "Predict Video Performance",
    icon=":material/rocket_launch:",
    type="primary",
    width="stretch",
)

# ═══════════════════════════════════════════════════════════════════════════════
# RESULTS
# ═══════════════════════════════════════════════════════════════════════════════
if predict_clicked:
    if not title.strip():
        st.warning("Please enter a video title before predicting.", icon=":material/warning:")
        st.stop()

    # Build input dict
    inputs = {
        "title": title,
        "description": description,
        "tags": tags_raw,
        "duration": duration,
        "category": category,
        "upload_hour": upload_hour,
        "upload_day": upload_day,
        "subscribers": subscribers,
        "channel_views": channel_views,
        "num_videos": num_videos,
        "channel_age_days": channel_age_days,
        "avg_likes": avg_likes,
        "avg_comments": avg_comments,
        "avg_views_hist": avg_views_hist,
        "brightness_score": brightness_score,
        "has_face": has_face,
        "has_text_thumbnail": has_text_thumbnail,
        "is_trending": is_trending,
        "is_seasonal": is_seasonal,
    }

    with st.spinner("Analysing all features..."):
        rf_pred, rf_proba = predict(rf_model, inputs)
        lr_pred, lr_proba = predict(lr_model, inputs) if lr_model is not None else ("N/A", {})

    st.divider()
    st.markdown('<p class="section-header">Prediction Results</p>', unsafe_allow_html=True)

    # ── 3-Column KPI Strip ────────────────────────────────────────────────────
    CLASS_META = {
        "High": {"cls": "kpi-tier-high", "range": ">100K views", "note": "Top-tier launch trajectory"},
        "Medium": {"cls": "kpi-tier-medium", "range": "10K–100K views", "note": "Solid mid-tier reach potential"},
        "Low": {"cls": "kpi-tier-low", "range": "<10K views", "note": "High optimisation headroom"},
    }
    meta = CLASS_META[rf_pred]
    confidence = rf_proba[rf_pred] * 100
    lr_conf = lr_proba.get(lr_pred, 0) * 100

    k1, k2, k3 = st.columns(3, gap="medium")
    with k1:
        st.markdown(f"""
        <div class="kpi-card">
          <div class="kpi-label">Prediction Tier</div>
          <div class="kpi-value {meta['cls']}">{html.escape(rf_pred)} Performance</div>
          <div class="kpi-sub">{meta['note']}</div>
        </div>
        """, unsafe_allow_html=True)
    with k2:
        st.markdown(f"""
        <div class="kpi-card">
          <div class="kpi-label">Expected Reach</div>
          <div class="kpi-value" style="color:{TEXT_PRIMARY};">{meta['range']}</div>
          <div class="kpi-sub">Projected view bracket</div>
        </div>
        """, unsafe_allow_html=True)
    with k3:
        st.markdown(f"""
        <div class="kpi-card">
          <div class="kpi-label">RF vs. LR Confidence</div>
          <div class="kpi-value" style="color:{TEXT_PRIMARY};">{confidence:.1f}% <span style="font-size:0.85rem;font-weight:600;color:{TEXT_MUTED};">RF</span></div>
          <div class="kpi-sub">LR baseline: <strong style="color:{TEXT_PRIMARY};">{html.escape(str(lr_pred))} ({lr_conf:.1f}%)</strong></div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height: 14px'></div>", unsafe_allow_html=True)

    # ── Charts Row (Bordered Containers) ──────────────────────────────────────
    chart_col1, chart_col2 = st.columns([1, 1.55], gap="medium")

    with chart_col1:
        with st.container(border=True):
            st.markdown('<p class="section-header" style="margin-bottom:6px;">Class Probabilities</p>', unsafe_allow_html=True)
            fig, ax = plt.subplots(figsize=(4.8, 3.3))
            fig.patch.set_facecolor(BG_SURFACE)
            ax.set_facecolor(BG_SURFACE)

            labels = ["High", "Medium", "Low"]
            values = [rf_proba.get(l, 0) * 100 for l in labels]
            colors = [ACCENT_GOOD, ACCENT_WARN, ACCENT_PRIMARY]
            bars = ax.barh(labels, values, color=colors, height=0.52)

            for bar, val in zip(bars, values):
                ax.text(
                    val + 1.5,
                    bar.get_y() + bar.get_height() / 2,
                    f"{val:.1f}%",
                    va="center",
                    color=TEXT_PRIMARY,
                    fontsize=10,
                    fontweight="bold",
                )

            ax.set_xlim(0, 114)
            ax.invert_yaxis()
            ax.set_xlabel("Probability (%)", color=TEXT_MUTED, fontsize=8.5)
            ax.tick_params(axis="x", colors=TEXT_MUTED, labelsize=8.5)
            ax.tick_params(axis="y", colors=TEXT_PRIMARY, labelsize=9.5)
            ax.spines[:].set_visible(False)
            ax.grid(axis="x", alpha=0.35, color=BORDER_SUBTLE)
            plt.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)

    with chart_col2:
        with st.container(border=True):
            st.markdown('<p class="section-header" style="margin-bottom:6px;">Top 15 Feature Importances (Random Forest)</p>', unsafe_allow_html=True)
            imp_df = get_feature_importances(rf_model, top_n=15)

            if not imp_df.empty:
                fig2, ax2 = plt.subplots(figsize=(7.4, 4.1))
                fig2.patch.set_facecolor(BG_SURFACE)
                ax2.set_facecolor(BG_SURFACE)

                colors_feat = [
                    ACCENT_PRIMARY if "word:" in str(f) else
                    "#38BDF8" if any(k in str(f) for k in ["subscribers", "channel", "avg", "ratio"]) else
                    ACCENT_WARN
                    for f in imp_df["feature"]
                ]

                ax2.barh(
                    imp_df["feature"][::-1],
                    imp_df["importance"][::-1],
                    color=list(reversed(colors_feat)),
                    height=0.62,
                )
                ax2.set_xlabel("Importance Score", color=TEXT_MUTED, fontsize=8.5)
                ax2.tick_params(axis="x", colors=TEXT_MUTED, labelsize=8)
                ax2.tick_params(axis="y", colors=TEXT_PRIMARY, labelsize=8)
                ax2.spines[:].set_visible(False)
                ax2.grid(axis="x", alpha=0.35, color=BORDER_SUBTLE)

                legend_handles = [
                    mpatches.Patch(color=ACCENT_PRIMARY, label="Text / NLP"),
                    mpatches.Patch(color="#38BDF8", label="Channel & engagement"),
                    mpatches.Patch(color=ACCENT_WARN, label="Metadata / SEO / external"),
                ]
                ax2.legend(
                    handles=legend_handles,
                    facecolor=BG_APP,
                    edgecolor=BORDER_SUBTLE,
                    labelcolor=TEXT_PRIMARY,
                    fontsize=7.5,
                    loc="lower right",
                )

                plt.tight_layout()
                st.pyplot(fig2, width="stretch")
                plt.close(fig2)
            else:
                st.info("Feature importance unavailable for this model type.")

    st.markdown("<div style='height: 16px'></div>", unsafe_allow_html=True)

    # ── Insights ──────────────────────────────────────────────────────────────
    st.markdown('<p class="section-header">Actionable Insights</p>', unsafe_allow_html=True)

    def _insight_row(kind: str, msg: str):
        is_strength = kind == "success"
        row_cls = "insight-good" if is_strength else "insight-warn"
        badge_cls = "badge-good" if is_strength else "badge-warn"
        badge_label = "Strength" if is_strength else "Tip"
        st.markdown(
            f'<div class="insight-row {row_cls}">'
            f'<span class="insight-badge {badge_cls}">{badge_label}</span>'
            f'<span>{html.escape(msg)}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

    ntags_computed = len([t for t in tags_raw.split(",") if t.strip()])
    kwm_computed = keyword_match_score(title, tags_raw)

    if rf_pred == "High":
        _insight_row("success", "Your video shows strong signals for HIGH performance.")
    elif rf_pred == "Medium":
        _insight_row("info", "Predicted MEDIUM performance. Small optimisations below could push it to High.")
    else:
        _insight_row("danger", "Predicted LOW performance. Review the recommendations below carefully.")

    if len(title) < 35:
        _insight_row("warning", "Title is too short (<35 chars). Aim for 50–70 characters to improve CTR.")
    elif len(title) > 90:
        _insight_row("warning", "Title is very long (>90 chars). YouTube truncates long titles in search results.")
    else:
        _insight_row("success", f"Title length ({len(title)} chars) is in the ideal range.")

    if ntags_computed < 5:
        _insight_row("danger", "Very few tags. Add at least 10–15 targeted tags for better discoverability.")
    elif ntags_computed < 10:
        _insight_row("warning", f"Only {ntags_computed} tags. Adding a few more relevant tags would help SEO.")
    else:
        _insight_row("success", f"Good tag count ({ntags_computed} tags).")

    if kwm_computed < 0.2:
        _insight_row("danger", "Keyword alignment is very low. Your tags don't reflect your title keywords.")
    elif kwm_computed < 0.4:
        _insight_row("warning", "Keyword alignment could be improved. Mirror key title words in your tags.")
    else:
        _insight_row("success", f"Keyword match score ({kwm_computed:.0%}) is strong.")

    if not has_face:
        _insight_row("warning", "No human face in thumbnail. Thumbnails with faces can boost CTR by ~35%.")
    else:
        _insight_row("success", "Human face detected in thumbnail. Great for CTR.")

    if not has_text_thumbnail:
        _insight_row("info", "Consider adding bold text to your thumbnail to clarify the video's value.")

    if not (14 <= upload_hour <= 20):
        _insight_row("info", f"Upload hour ({upload_hour:02d}:00) is outside peak time. 2 PM–8 PM gets ~15% more initial views.")
    else:
        _insight_row("success", f"Upload hour ({upload_hour:02d}:00) is within peak engagement time.")

    if upload_day in ["Monday", "Tuesday"]:
        _insight_row("info", "Monday/Tuesday uploads can underperform. Wed–Sat are typically stronger days.")
    else:
        _insight_row("success", f"{upload_day} is a good upload day.")

    if not is_trending:
        _insight_row("info", "Your video is not tied to a trending topic. Riding trends can multiply views 2–4x.")

    if subscribers < 1_000:
        _insight_row("info", "Small channel detected. Prioritise SEO and trending topics to maximise organic reach.")
    elif subscribers > 100_000:
        _insight_row("success", "Large channel — your subscriber base gives this video a strong launch boost.")

    lvr_val = avg_likes / max(avg_views_hist, 1)
    if lvr_val < 0.02:
        _insight_row("warning", "Historical like-to-view ratio is low. Use a clear call-to-action to drive likes.")

    st.markdown("<div style='height: 14px'></div>", unsafe_allow_html=True)

    # ── Title Optimisation & Tag Recommendations (2-Column Pill Cards) ────────
    opt_col1, opt_col2 = st.columns(2, gap="medium")

    with opt_col1:
        missing_pw = [pw for pw in HIGH_POWER_WORDS if pw.lower() not in title.lower()]
        if missing_pw:
            pw_pills = "".join(
                f'<span class="tag-pill"><span class="tag-pill-plus">+</span>{html.escape(pw)}</span>'
                for pw in missing_pw[:6]
            )
            st.markdown(f"""
            <div class="suggest-card">
              <div class="seo-card-header" style="margin-bottom:4px;">Title Optimisation Suggestions</div>
              <div style="font-size:0.84rem;color:{TEXT_MUTED};">Consider weaving these high-performing power words into your title:</div>
              <div class="pill-group">{pw_pills}</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.success("Your title already contains several high-performing keywords.", icon=":material/check_circle:")

    with opt_col2:
        current_tags_lower = set(t.strip().lower() for t in tags_raw.split(","))
        missing_tags = [t for t in RECOMMENDED_TAGS if t not in current_tags_lower]
        if missing_tags:
            tag_pills = "".join(
                f'<span class="tag-pill"><span class="tag-pill-plus">+</span>{html.escape(t)}</span>'
                for t in missing_tags[:10]
            )
            st.markdown(f"""
            <div class="suggest-card">
              <div class="seo-card-header" style="margin-bottom:4px;">Recommended Tags to Add</div>
              <div style="font-size:0.84rem;color:{TEXT_MUTED};">Add these relevant tags to broaden search and suggested reach:</div>
              <div class="pill-group">{tag_pills}</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.success("Your tags already cover the most recommended keywords.", icon=":material/check_circle:")
