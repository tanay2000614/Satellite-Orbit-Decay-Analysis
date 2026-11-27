#!/usr/bin/env python
r"""
run_phase3.py
=============
Standalone runner script for Phase 3 of the Satellite Orbit Decay project.

Run from the project root directory:
    .venv\Scripts\python.exe run_phase3.py
"""

import os
import sys

# Safe stdout handling for Windows terminals
if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

# Ensure project root is on sys.path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

TRAIN_PATH = os.path.join(PROJECT_ROOT, 'data', 'processed', 'features_train.csv')
INF_PATH   = os.path.join(PROJECT_ROOT, 'data', 'processed', 'features_inference.csv')
MERGED_PATH = os.path.join(PROJECT_ROOT, 'data', 'processed', 'merged_satellite_data.csv')

if not os.path.exists(TRAIN_PATH) or not os.path.exists(INF_PATH):
    print("[INFO] Phase 2 feature files missing -- running Phase 2 pipeline...")
    from src.physics_baseline import build_feature_dataset
    build_feature_dataset(
        input_path=MERGED_PATH,
        output_train_path=TRAIN_PATH,
        output_inference_path=INF_PATH
    )
else:
    print(f"[INFO] Feature files found:\n  {TRAIN_PATH}\n  {INF_PATH}")

from src.ml_models import run_phase3_pipeline

FIG_DIR    = os.path.join(PROJECT_ROOT, 'reports', 'figures')
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')

all_results, best_result, df_predictions = run_phase3_pipeline(
    train_path=TRAIN_PATH,
    inference_path=INF_PATH,
    fig_dir=FIG_DIR,
    models_dir=MODELS_DIR
)

print("\n" + "=" * 60)
print("PHASE 3 COMPLETE")
print("=" * 60)
print(f"Best model:       {best_result['name']}")
print(f"Best Test R2:     {best_result['test_r2']:.4f}")
print(f"Best Test MAE:    {best_result['test_mae']:.1f} days")
print(f"Best Test RMSE:   {best_result['test_rmse']:.1f} days")
print(f"\nPlots saved to:   {FIG_DIR}")
print(f"Models saved to:  {MODELS_DIR}")
if len(df_predictions) > 0:
    pred_file = os.path.join(PROJECT_ROOT, 'data', 'processed', 'phase3_active_predictions.csv')
    print(f"Predictions:      {pred_file}")
print("=" * 60)
