# YouTube Video Success Predictor

An end-to-end Machine Learning web application that predicts whether a YouTube video will achieve **Low**, **Medium**, or **High** view performance — before you publish it — built with a **pure HTML, CSS, and JavaScript** frontend that runs client-side and deploys directly to **GitHub Pages**.

---

## Features

| Category | Feature |
|---|---|
| Content (NLP) | Title · Description · Tags (TF-IDF + Bigrams) |
| Video Metadata | Duration · Category · Upload Hour · Upload Day |
| Channel Stats | Subscribers · Total Views · Videos · Channel Age |
| Historical Engagement | Avg Likes · Avg Comments · Avg Views · Ratios |
| Thumbnail Signals | Brightness · Human Face · Text Overlay |
| SEO Signals | Title Length · Tag Count · Keyword Match Score |
| External Factors | Trending Topic · Seasonal Relevance |

---

## Models

| Model | Role |
|---|---|
| Logistic Regression | Baseline (fast, interpretable) |
| Random Forest (300 trees) | Primary (high accuracy, feature importance) |

`export_model.py` exports the trained `scikit-learn` pipelines (`model/rf_model.pkl` and `model/lr_model.pkl`) into `model/model_weights.json`, enabling `js/ml_engine.js` to run exact inference directly in the browser with no Python server required at runtime.

---

## Project Structure

```
YVSP/
├── index.html               ← Pure HTML frontend entry point
├── css/
│   └── styles.css           ← Modern Creator Studio dark UI stylesheet
├── js/
│   ├── ml_engine.js         ← Client-side TF-IDF + RF + LR inference engine
│   └── app.js               ← UI interactivity, Live SEO preview, charts, insights
├── dataset/
│   ├── generate_data.py     ← Synthetic data generator (6,000 samples)
│   └── youtube_data.csv     ← Generated dataset (auto-created)
├── model/
│   ├── lr_model.pkl         ← Logistic Regression pipeline
│   ├── rf_model.pkl         ← Random Forest pipeline (primary)
│   ├── model_weights.js     ← Browser-ready JS weights (works offline & file://)
│   └── model_weights.json   ← Browser-ready JSON weights
├── preprocessing/
│   └── preprocess.py        ← Shared ColumnTransformer definition
├── utils/
│   ├── data_processing.py   ← Feature engineering & text cleaning
│   └── model_training.py    ← Train · Evaluate · Save · Predict
├── train_model.py           ← One-command training & export orchestrator
├── export_model.py          ← Exports .pkl models to model_weights.{js,json}
├── requirements.txt
└── README.md
```

---

## Quick Start (Local)

### 1. Run the HTML/CSS/JS Frontend Immediately

Trained weights (`model/model_weights.js` and `model/model_weights.json`) are already included, so you can open `index.html` directly or serve it over HTTP:

```powershell
python -m http.server 8000
```

Open [http://localhost:8000](http://localhost:8000) in your browser.

### 2. Retrain Models (Optional)

If you modify `dataset/generate_data.py` or feature engineering:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python train_model.py
```

This regenerates `dataset/youtube_data.csv`, trains both models, saves `.pkl` files, and automatically updates `model/model_weights.json`.

---

## Deploy to GitHub Pages

1. Commit and push all files (including `index.html`, `css/`, `js/`, and `model/model_weights.json`):
   ```powershell
   git add index.html css/ js/ model/model_weights.js model/model_weights.json export_model.py train_model.py README.md
   git commit -m "Add pure HTML/CSS/JS frontend for GitHub Pages"
   git push origin main
   ```
2. On GitHub, open your repository **Settings → Pages**.
3. Under **Build and deployment**:
   - **Source:** `Deploy from a branch`
   - **Branch:** `main` and `/ (root)`
4. Click **Save**. After 1–2 minutes, your site will be live at `https://sanjaykumarai.github.io/YSVP/`.
