# 🎥 YouTube Video Success Predictor

A professional, end-to-end Machine Learning system that predicts whether a YouTube video will achieve **Low**, **Medium**, or **High** view performance — before you publish it.

---

## 🎯 Features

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

## 🧠 Models

| Model | Role |
|---|---|
| Logistic Regression | Baseline (fast, interpretable) |
| Random Forest (300 trees) | Primary (high accuracy, feature importance) |

---

## 📁 Project Structure

```
YVSP/
├── app/
│   └── main.py              ← Streamlit frontend
├── dataset/
│   ├── generate_data.py     ← Synthetic data generator (6,000 samples)
│   └── youtube_data.csv     ← Generated dataset (auto-created)
├── model/
│   ├── lr_model.pkl         ← Logistic Regression pipeline
│   └── rf_model.pkl         ← Random Forest pipeline (primary)
├── preprocessing/
│   └── preprocess.py        ← Shared ColumnTransformer definition
├── utils/
│   ├── data_processing.py   ← Feature engineering & text cleaning
│   └── model_training.py    ← Train · Evaluate · Save · Predict
├── train_model.py           ← One-command training orchestrator
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### 1. Set up the virtual environment (recommended)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Train the models

```powershell
python train_model.py
```

This will:
- Generate `dataset/youtube_data.csv` (6,000 records, balanced classes)
- Engineer all 30+ features
- Train Logistic Regression + Random Forest
- Print accuracy / F1 / confusion matrix for both
- Save `model/lr_model.pkl` and `model/rf_model.pkl`

### 3. Launch the app

```powershell
streamlit run app/main.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## 📊 Expected Model Performance

| Model | Expected Accuracy | Notes |
|---|---|---|
| Logistic Regression | ~80–85% | Baseline |
| Random Forest | ~90–95% | Primary predictor |

---

## 💡 App Capabilities

- **Predict** success category with confidence scores
- **Visualise** class probabilities (bar chart)
- **Explain** prediction via feature importance chart
- **Suggest** power words for title optimisation
- **Recommend** high-performing tags to add
- **Generate** actionable insights for every input signal
