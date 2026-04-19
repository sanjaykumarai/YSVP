"""
train_model.py
--------------
End-to-end training pipeline:
  1. Generate (or re-generate) the synthetic dataset.
  2. Load and engineer features.
  3. Train Logistic Regression + Random Forest.
  4. Save both models to model/.

Run from the project root:
    python train_model.py
"""

import os
import sys

# Ensure the project root is always on sys.path regardless of CWD
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dataset.generate_data   import generate_youtube_data
from utils.data_processing   import load_and_preprocess
from utils.model_training    import train_models, save_models


def main() -> None:
    print("=" * 60)
    print("  YouTube Video Success Predictor — Training Pipeline")
    print("=" * 60)

    # 1. Generate fresh dataset (always regenerates to pick up any changes)
    generate_youtube_data(num_samples=6000, output_path="dataset/youtube_data.csv")
    print()

    # 2. Load & engineer features
    df = load_and_preprocess("dataset/youtube_data.csv")
    print()

    # 3. Train both models and evaluate
    lr_pipeline, rf_pipeline, _, _ = train_models(df)
    print()

    # 4. Persist
    save_models(lr_pipeline, rf_pipeline, model_dir="model")

    print("\n" + "=" * 60)
    print("  [OK] Pipeline complete!")
    print("  [OK] Launch the app:  streamlit run app/main.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
