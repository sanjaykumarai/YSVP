"""
app/main.py
-----------
Streamlit frontend for the YouTube Video Success Predictor.

Features:
  - Organised input sections (Content · Video · Channel · Engagement · Thumbnail & SEO · External)
  - Real-time SEO metric computation
  - Prediction with confidence scores
  - Feature importance chart
  - Actionable insights panel
  - Title optimisation + tag recommendations
"""

import os
import sys
import joblib
import numpy  as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── Path setup (works whether launched from project root or app/) ─────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import streamlit as st
from utils.model_training  import predict, get_feature_importances
from utils.data_processing import keyword_match_score

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="YouTube Video Success Predictor",
    page_icon="🎥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Theming / Custom CSS ──────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif !important; }

/* Hero banner */
.hero {
    background: linear-gradient(135deg, #ff0000 0%, #8b0000 45%, #0a0b1e 100%);
    padding: 36px 32px 28px;
    border-radius: 18px;
    margin-bottom: 28px;
    text-align: center;
}
.hero h1  { color: #ffffff; font-size: 2.4rem; font-weight: 800; margin: 0; }
.hero p   { color: rgba(255,255,255,0.82); font-size: 1.05rem; margin-top: 8px; }

/* Section headers */
.section-header {
    font-size: 1.05rem; font-weight: 700;
    color: #ff4b4b; letter-spacing: 0.04em;
    text-transform: uppercase; margin-bottom: 4px;
}

/* Prediction result card */
.result-card {
    padding: 22px 28px; border-radius: 14px;
    border: 1px solid rgba(255,255,255,0.08);
    background: #13141f;
}
.result-high   { border-left: 6px solid #00e676; }
.result-medium { border-left: 6px solid #ffd740; }
.result-low    { border-left: 6px solid #ff5252; }

/* Insight chips */
.insight-success { background:#0a2e0a; border:1px solid #00e676; color:#00e676; border-radius:8px; padding:10px 14px; margin:6px 0; font-size:0.9rem; }
.insight-warning { background:#2e1f00; border:1px solid #ffd740; color:#ffd740; border-radius:8px; padding:10px 14px; margin:6px 0; font-size:0.9rem; }
.insight-info    { background:#0a1a2e; border:1px solid #40a9ff; color:#40a9ff; border-radius:8px; padding:10px 14px; margin:6px 0; font-size:0.9rem; }
.insight-danger  { background:#2e0a0a; border:1px solid #ff5252; color:#ff5252; border-radius:8px; padding:10px 14px; margin:6px 0; font-size:0.9rem; }

/* Predict button override */
div.stButton > button {
    background: linear-gradient(90deg, #ff0000, #cc0000);
    color: white; font-weight: 700; font-size: 1.1rem;
    border: none; border-radius: 10px; padding: 14px;
    width: 100%; cursor: pointer; transition: opacity 0.2s;
}
div.stButton > button:hover { opacity: 0.88; }

/* Sidebar */
[data-testid="stSidebar"] { background: #0d0e1a; }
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
CATEGORIES  = ["Education", "Entertainment", "Tech", "Gaming",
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

# ── Hero ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <h1>🎥 YouTube Video Success Predictor</h1>
  <p>Predict your video's performance <em>before</em> you publish — powered by Machine Learning</p>
</div>
""", unsafe_allow_html=True)

# ── Guard: models must be trained ────────────────────────────────────────────
if rf_model is None:
    st.error(
        "**Model not found.** Please run `python train_model.py` in the project "
        "root first to generate and train the models.",
        icon="🚨",
    )
    st.stop()

# ═══════════════════════════════════════════════════════════════════════════════
# SIDEBAR — Channel & Historical Engagement
# ═══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 📡 Channel Profile")
    st.caption("Enter your channel's current statistics.")

    subscribers     = st.number_input("Subscribers",          min_value=0,     value=5_000,    step=500)
    channel_views   = st.number_input("Total Channel Views",  min_value=0,     value=200_000,  step=5_000)
    num_videos      = st.number_input("Videos Published",     min_value=1,     value=30,       step=1)
    channel_age_days = st.number_input("Channel Age (days)",  min_value=1,     value=365,      step=30)

    st.divider()
    st.markdown("## 💬 Historical Engagement")
    st.caption("Average values across your last 10–20 videos.")

    avg_views_hist = st.number_input("Avg Views / video",    min_value=0,  value=3_000,   step=100)
    avg_likes      = st.number_input("Avg Likes / video",    min_value=0,  value=120,     step=10)
    avg_comments   = st.number_input("Avg Comments / video", min_value=0,  value=15,      step=5)

    # Compute and display ratios
    lvr = round(avg_likes    / max(avg_views_hist, 1), 4)
    cvr = round(avg_comments / max(avg_views_hist, 1), 4)
    st.metric("Like-to-View Ratio",    f"{lvr:.4f}")
    st.metric("Comment-to-View Ratio", f"{cvr:.4f}")

# ═══════════════════════════════════════════════════════════════════════════════
# MAIN — Tabs for different input groups
# ═══════════════════════════════════════════════════════════════════════════════
tab_content, tab_video, tab_thumb, tab_external = st.tabs([
    "📝 Content", "🎬 Video Info", "🖼️ Thumbnail & SEO", "🌟 External Factors"
])

# ── Tab 1: Content ────────────────────────────────────────────────────────────
with tab_content:
    st.markdown('<p class="section-header">Content Details</p>', unsafe_allow_html=True)
    c1, c2 = st.columns([2, 1])
    with c1:
        title = st.text_input(
            "Video Title ✏️",
            value="How to Build an AI App in 30 Days — Complete Guide",
            help="Aim for 50–70 characters for best CTR.",
        )
        description = st.text_area(
            "Description 📄",
            value="In this video I walk through everything you need to build a full AI-powered application from scratch. Subscribe for weekly uploads!",
            height=110,
            help="Richer descriptions improve search ranking.",
        )
        tags_raw = st.text_input(
            "Tags 🏷️  (comma-separated)",
            value="ai, tutorial, how to, machine learning, python, beginner, guide, 2024",
            help="Use 10–15 targeted tags that match your title keywords.",
        )
    with c2:
        st.markdown("**Live SEO Preview**")

        # Real-time computed SEO metrics
        tlen   = len(title)
        ntags  = len([t for t in tags_raw.split(",") if t.strip()])
        kwm    = keyword_match_score(title, tags_raw)

        tlen_color = "#00e676" if 40 <= tlen <= 80 else "#ffd740" if tlen < 40 else "#ff5252"
        tag_color  = "#00e676" if ntags >= 10 else "#ffd740" if ntags >= 5 else "#ff5252"
        kwm_color  = "#00e676" if kwm >= 0.4  else "#ffd740" if kwm >= 0.2 else "#ff5252"

        st.markdown(
            f"- Title length: <span style='color:{tlen_color};font-weight:700'>{tlen} chars</span>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"- Tags count: <span style='color:{tag_color};font-weight:700'>{ntags}</span>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"- Keyword match: <span style='color:{kwm_color};font-weight:700'>{kwm:.0%}</span>",
            unsafe_allow_html=True,
        )

        st.markdown("---")
        st.markdown("**Top power words to use:**")
        for pw in HIGH_POWER_WORDS[:7]:
            in_title = pw.lower() in title.lower()
            mark = "✅" if in_title else "➕"
            st.markdown(f"{mark} `{pw}`")

# ── Tab 2: Video Info ─────────────────────────────────────────────────────────
with tab_video:
    st.markdown('<p class="section-header">Video Metadata</p>', unsafe_allow_html=True)
    v1, v2 = st.columns(2)
    with v1:
        category    = st.selectbox("Category 📂", CATEGORIES, index=0)
        dur_min     = st.slider("Duration (minutes) ⏱️", 1, 90, 12)
        duration    = dur_min * 60
    with v2:
        upload_day  = st.selectbox("Upload Day 📅", UPLOAD_DAYS, index=3)
        upload_hour = st.slider("Upload Hour (24h) 🕐", 0, 23, 16,
                                help="14:00–20:00 (2PM–8PM) is typically peak engagement time.")
    st.caption(f"Selected upload slot:  **{upload_day}** at **{upload_hour:02d}:00**")

# ── Tab 3: Thumbnail & SEO ────────────────────────────────────────────────────
with tab_thumb:
    st.markdown('<p class="section-header">Thumbnail Signals</p>', unsafe_allow_html=True)
    t1, t2, t3 = st.columns(3)
    with t1:
        brightness_score  = st.slider("Brightness Score 🌟", 0.0, 1.0, 0.70, 0.01,
                                      help="0 = Very dark  |  1 = Very bright")
    with t2:
        has_face          = int(st.checkbox("Human face in thumbnail 😊", value=True,
                                            help="Thumbnails with faces get ~35% higher CTR"))
    with t3:
        has_text_thumbnail = int(st.checkbox("Text overlay on thumbnail 🔤", value=True,
                                             help="Bold text on thumbnails boosts click-through"))

# ── Tab 4: External Factors ───────────────────────────────────────────────────
with tab_external:
    st.markdown('<p class="section-header">External / Contextual Signals</p>', unsafe_allow_html=True)
    e1, e2 = st.columns(2)
    with e1:
        is_trending = int(st.checkbox("🔥 Trending topic", value=False,
                                      help="Topics currently trending on YouTube / social media"))
    with e2:
        is_seasonal = int(st.checkbox("🎄 Seasonal relevance", value=False,
                                      help="Video tied to a holiday, season, or recurring event"))

# ═══════════════════════════════════════════════════════════════════════════════
# PREDICT BUTTON
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("<br>", unsafe_allow_html=True)
predict_clicked = st.button("🚀 Predict Video Performance", use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# RESULTS
# ═══════════════════════════════════════════════════════════════════════════════
if predict_clicked:
    if not title.strip():
        st.warning("Please enter a video title before predicting.", icon="⚠️")
        st.stop()

    # Build input dict
    inputs = {
        "title":              title,
        "description":        description,
        "tags":               tags_raw,
        "duration":           duration,
        "category":           category,
        "upload_hour":        upload_hour,
        "upload_day":         upload_day,
        "subscribers":        subscribers,
        "channel_views":      channel_views,
        "num_videos":         num_videos,
        "channel_age_days":   channel_age_days,
        "avg_likes":          avg_likes,
        "avg_comments":       avg_comments,
        "avg_views_hist":     avg_views_hist,
        "brightness_score":   brightness_score,
        "has_face":           has_face,
        "has_text_thumbnail": has_text_thumbnail,
        "is_trending":        is_trending,
        "is_seasonal":        is_seasonal,
    }

    with st.spinner("Analysing all features …"):
        rf_pred, rf_proba = predict(rf_model, inputs)
        lr_pred, lr_proba = predict(lr_model, inputs)

    st.divider()
    st.markdown("## 🎯 Prediction Results")

    # ── Primary result card ───────────────────────────────────────────────
    CLASS_META = {
        "High":   {"css": "result-high",   "emoji": "🔥", "range": ">100K views",   "color": "#00e676"},
        "Medium": {"css": "result-medium", "emoji": "📈", "range": "10K–100K views","color": "#ffd740"},
        "Low":    {"css": "result-low",    "emoji": "📉", "range": "<10K views",     "color": "#ff5252"},
    }
    meta       = CLASS_META[rf_pred]
    confidence = rf_proba[rf_pred] * 100

    col_a, col_b = st.columns([1, 1])

    with col_a:
        st.markdown(
            f"""
            <div class="result-card {meta['css']}">
              <h2 style="color:{meta['color']};margin:0">{meta['emoji']} {rf_pred} Performance</h2>
              <p style="color:#aaa;margin:4px 0 12px">Expected reach: <strong style="color:white">{meta['range']}</strong></p>
              <p style="color:#aaa;margin:0">RF Confidence: <strong style="color:{meta['color']};font-size:1.3rem">{confidence:.1f}%</strong></p>
              <p style="color:#666;font-size:0.82rem;margin-top:6px">LR baseline: {lr_pred} ({lr_proba.get(lr_pred,0)*100:.1f}%)</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_b:
        # Probability bar chart
        fig, ax = plt.subplots(figsize=(5, 2.8))
        fig.patch.set_facecolor("#13141f")
        ax.set_facecolor("#13141f")

        labels  = ["High", "Medium", "Low"]
        values  = [rf_proba.get(l, 0) * 100 for l in labels]
        colors  = ["#00e676", "#ffd740", "#ff5252"]
        bars    = ax.barh(labels, values, color=colors, height=0.55)

        for bar, val in zip(bars, values):
            ax.text(val + 0.5, bar.get_y() + bar.get_height() / 2,
                    f"{val:.1f}%", va="center", color="white", fontsize=11, fontweight="bold")

        ax.set_xlim(0, 110)
        ax.set_xlabel("Probability (%)", color="white", fontsize=9)
        ax.tick_params(colors="white", labelsize=10)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", alpha=0.15, color="white")
        ax.set_title("Class Probabilities", color="white", fontsize=11, fontweight="bold", pad=10)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    # ── Feature importance chart ──────────────────────────────────────────
    st.markdown("### 🔬 What Drove This Prediction?")
    imp_df = get_feature_importances(rf_model, top_n=15)

    if not imp_df.empty:
        fig2, ax2 = plt.subplots(figsize=(9, 5))
        fig2.patch.set_facecolor("#13141f")
        ax2.set_facecolor("#13141f")

        colors_feat = [
            "#ff4b4b" if "word:" in str(f) else
            "#40a9ff" if any(k in str(f) for k in ["subscribers","channel","avg","ratio"]) else
            "#ffd740"
            for f in imp_df["feature"]
        ]

        bars2 = ax2.barh(
            imp_df["feature"][::-1],
            imp_df["importance"][::-1],
            color=list(reversed(colors_feat)),
            height=0.65,
        )
        ax2.set_xlabel("Importance Score", color="white", fontsize=9)
        ax2.tick_params(colors="white", labelsize=8)
        ax2.spines[:].set_visible(False)
        ax2.grid(axis="x", alpha=0.15, color="white")
        ax2.set_title("Top 15 Feature Importances (Random Forest)", color="white",
                      fontsize=11, fontweight="bold", pad=10)

        legend_handles = [
            mpatches.Patch(color="#ff4b4b", label="Text / NLP features"),
            mpatches.Patch(color="#40a9ff", label="Channel & engagement"),
            mpatches.Patch(color="#ffd740", label="Metadata / SEO / external"),
        ]
        ax2.legend(handles=legend_handles, facecolor="#0d0e1a",
                   labelcolor="white", fontsize=8, loc="lower right")

        plt.tight_layout()
        st.pyplot(fig2)
        plt.close()
    else:
        st.info("Feature importance unavailable for this model type.")

    # ── Insights ──────────────────────────────────────────────────────────
    st.markdown("### 💡 Actionable Insights")

    def _chip(kind: str, msg: str):
        st.markdown(f'<div class="insight-{kind}">{msg}</div>', unsafe_allow_html=True)

    ntags_computed = len([t for t in tags_raw.split(",") if t.strip()])
    kwm_computed   = keyword_match_score(title, tags_raw)

    if rf_pred == "High":
        _chip("success", "🔥 Your video shows strong signals for HIGH performance. Great work!")
    elif rf_pred == "Medium":
        _chip("info", "📊 Predicted MEDIUM performance. Small optimisations below could push it to High.")
    else:
        _chip("danger", "📉 Predicted LOW performance. Review the recommendations below carefully.")

    if len(title) < 35:
        _chip("warning", "📝 Title is too short (<35 chars). Aim for 50–70 characters to improve CTR.")
    elif len(title) > 90:
        _chip("warning", "📝 Title is very long (>90 chars). YouTube truncates long titles in search results.")
    else:
        _chip("success", f"✅ Title length ({len(title)} chars) is in the ideal range.")

    if ntags_computed < 5:
        _chip("danger",  "🏷️ Very few tags. Add at least 10–15 targeted tags for better discoverability.")
    elif ntags_computed < 10:
        _chip("warning", f"🏷️ Only {ntags_computed} tags. Adding a few more relevant tags would help SEO.")
    else:
        _chip("success", f"✅ Good tag count ({ntags_computed} tags).")

    if kwm_computed < 0.2:
        _chip("danger",  "🔍 Keyword alignment is very low. Your tags don't reflect your title keywords.")
    elif kwm_computed < 0.4:
        _chip("warning", "🔍 Keyword alignment could be improved. Mirror key title words in your tags.")
    else:
        _chip("success", f"✅ Keyword match score ({kwm_computed:.0%}) is strong.")

    if not has_face:
        _chip("warning", "😊 No human face in thumbnail. Thumbnails with faces can boost CTR by ~35%.")
    else:
        _chip("success", "✅ Human face detected in thumbnail. Great for CTR!")

    if not has_text_thumbnail:
        _chip("info", "🔤 Consider adding bold text to your thumbnail to clarify the video's value.")

    if not (14 <= upload_hour <= 20):
        _chip("info", f"⏰ Upload hour ({upload_hour:02d}:00) is outside peak time. 2 PM–8 PM gets ~15% more initial views.")
    else:
        _chip("success", f"✅ Upload hour ({upload_hour:02d}:00) is within peak engagement time.")

    if upload_day in ["Monday", "Tuesday"]:
        _chip("info", "📅 Monday/Tuesday uploads can underperform. Wed–Sat are typically stronger days.")
    else:
        _chip("success", f"✅ {upload_day} is a good upload day.")

    if not is_trending:
        _chip("info", "🔥 Your video is not tied to a trending topic. Riding trends can multiply views 2–4×.")

    if subscribers < 1_000:
        _chip("info", "📈 Small channel detected. Prioritise SEO and trending topics to maximise organic reach.")
    elif subscribers > 100_000:
        _chip("success", "✅ Large channel — your subscriber base gives this video a strong launch boost.")

    lvr_val = avg_likes / max(avg_views_hist, 1)
    if lvr_val < 0.02:
        _chip("warning", "👍 Historical like-to-view ratio is low. Use a clear call-to-action to drive likes.")

    # ── Title optimisation suggestions ────────────────────────────────────
    st.markdown("### ✨ Title Optimisation Suggestions")
    missing_pw = [pw for pw in HIGH_POWER_WORDS if pw.lower() not in title.lower()]
    if missing_pw:
        sugg = ", ".join(f"`{pw}`" for pw in missing_pw[:6])
        st.info(
            f"Your title is missing some high-performing power words. "
            f"Consider adding: {sugg}",
            icon="💡",
        )
    else:
        st.success("Your title already contains several high-performing keywords. Well done!", icon="🏆")

    # ── Tag recommendations ───────────────────────────────────────────────
    st.markdown("### 🏷️ Recommended Tags to Add")
    current_tags_lower = set(t.strip().lower() for t in tags_raw.split(","))
    missing_tags = [t for t in RECOMMENDED_TAGS if t not in current_tags_lower]
    if missing_tags:
        st.markdown(" ".join(f"`{t}`" for t in missing_tags[:10]))
    else:
        st.success("Your tags already cover the most recommended keywords!", icon="✅")
