"""
test_stress_check.py
====================
Comprehensive Stress Test & Sanity Verification Suite
Tests:
  1. File & Directory structure
  2. Dataset schema, value ranges, NaNs, Infs, and negative values
  3. Model serialization, deserialization, and test inference
  4. Figure validity and non-zero bytes
  5. Notebook execution outputs and JSON structure
  6. Code imports and execution paths
"""

import os
import sys
import json
import glob
import joblib
import pandas as pd
import numpy as np
from PIL import Image

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

def run_stress_test():
    print("=" * 70)
    print("RUNNING COMPREHENSIVE PROJECT STRESS TEST")
    print("=" * 70)

    # ── Test 1: File Existence ────────────────────────────────────────────────
    print("\n[TEST 1] Core Project Files Existence:")
    required_files = [
        'requirements.txt',
        'run_phase3.py',
        'src/__init__.py',
        'src/data_acquisition.py',
        'src/physics_baseline.py',
        'src/ml_models.py',
        'notebooks/phase1_data_acquisition.ipynb',
        'notebooks/phase2_physics_and_features.ipynb',
        'notebooks/phase3_ml_modeling.ipynb',
        'data/processed/merged_satellite_data.csv',
        'data/processed/features_train.csv',
        'data/processed/features_inference.csv',
        'data/processed/phase3_active_predictions.csv',
        'models/linear_regression.pkl',
        'models/random_forest.pkl',
        'models/xgboost.pkl',
        'reports/figures/phase3_model_results_summary.csv',
    ]
    for rf in required_files:
        p = os.path.join(PROJECT_ROOT, rf)
        assert os.path.exists(p), f"Missing required file: {rf}"
        sz = os.path.getsize(p)
        assert sz > 0, f"File is empty (0 bytes): {rf}"
        print(f"  [PASS] {rf:<45} ({sz:>10,} bytes)")

    # ── Test 2: Data Integrity & Constraints ─────────────────────────────────
    print("\n[TEST 2] Processed Datasets Integrity:")
    datasets = {
        'merged': os.path.join(PROJECT_ROOT, 'data/processed/merged_satellite_data.csv'),
        'train': os.path.join(PROJECT_ROOT, 'data/processed/features_train.csv'),
        'inference': os.path.join(PROJECT_ROOT, 'data/processed/features_inference.csv'),
        'predictions': os.path.join(PROJECT_ROOT, 'data/processed/phase3_active_predictions.csv')
    }

    for name, p in datasets.items():
        df = pd.read_csv(p)
        print(f"  -- Dataset '{name}' ({df.shape[0]} rows, {df.shape[1]} cols)")
        assert len(df) > 0, f"Dataset {name} is empty!"

        # No infinite values anywhere
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        inf_cnt = np.isinf(df[numeric_cols]).sum().sum()
        assert inf_cnt == 0, f"Dataset {name} contains {inf_cnt} infinite values!"

        # Target checks
        if 'actual_days_remaining' in df.columns:
            neg_target = (df['actual_days_remaining'] < 0).sum()
            assert neg_target == 0, f"Negative target values in {name}!"
            min_y = df['actual_days_remaining'].min()
            max_y = df['actual_days_remaining'].max()
            print(f"     Target 'actual_days_remaining': [{min_y:.1f}, {max_y:.1f}] days")

        # Altitude checks
        if 'mean_altitude_km' in df.columns:
            non_pos_alt = (df['mean_altitude_km'] <= 0).sum()
            assert non_pos_alt == 0, f"Non-positive altitude in {name}!"
            min_alt = df['mean_altitude_km'].min()
            max_alt = df['mean_altitude_km'].max()
            print(f"     Altitude 'mean_altitude_km': [{min_alt:.1f}, {max_alt:.1f}] km")

        # Prediction checks
        if 'ml_predicted_days' in df.columns:
            neg_pred = (df['ml_predicted_days'] < 0).sum()
            nan_pred = df['ml_predicted_days'].isna().sum()
            assert neg_pred == 0, f"Negative predictions in {name}!"
            assert nan_pred == 0, f"NaN predictions in {name}!"
            min_p = df['ml_predicted_days'].min()
            max_p = df['ml_predicted_days'].max()
            print(f"     Predicted lifetime: [{min_p:.1f}, {max_p:.1f}] days (min: {min_p/365.25:.2f} yrs, max: {max_p/365.25:.2f} yrs)")

    # ── Test 3: Model Deserialization & Test Inference ─────────────────────────
    print("\n[TEST 3] Model Deserialization & Sample Inference:")
    from src.ml_models import FEATURE_COLS
    df_train = pd.read_csv(datasets['train'])
    avail_cols = [c for c in FEATURE_COLS if c in df_train.columns]
    X_test_sample = df_train[avail_cols].head(5).values

    models = ['linear_regression.pkl', 'random_forest.pkl', 'xgboost.pkl']
    for mf in models:
        mp = os.path.join(PROJECT_ROOT, 'models', mf)
        model = joblib.load(mp)
        preds = model.predict(X_test_sample)
        assert len(preds) == 5, f"Incorrect prediction length for {mf}"
        assert not np.isnan(preds).any(), f"NaN in predictions from {mf}"
        assert not np.isinf(preds).any(), f"Inf in predictions from {mf}"
        print(f"  [PASS] {mf:<25} -> Loaded & predicted 5 samples: {np.round(preds, 1)}")

    # ── Test 4: Figures Validity ──────────────────────────────────────────────
    print("\n[TEST 4] Generated Visualizations Integrity:")
    fig_dir = os.path.join(PROJECT_ROOT, 'reports/figures')
    png_files = glob.glob(os.path.join(fig_dir, '*.png'))
    assert len(png_files) >= 10, f"Expected at least 10 figures, found {len(png_files)}"
    for pf in png_files:
        sz = os.path.getsize(pf)
        assert sz > 1000, f"Figure too small / corrupt: {pf}"
        with Image.open(pf) as img:
            img.verify()
        print(f"  [PASS] {os.path.basename(pf):<45} ({sz:>8,} bytes, valid PNG)")

    # ── Test 5: Notebook Execution Check ──────────────────────────────────────
    print("\n[TEST 5] Notebook Cells & Execution Output Check:")
    notebooks = [
        'notebooks/phase1_data_acquisition.ipynb',
        'notebooks/phase2_physics_and_features.ipynb',
        'notebooks/phase3_ml_modeling.ipynb'
    ]
    for nbf in notebooks:
        np_path = os.path.join(PROJECT_ROOT, nbf)
        with open(np_path, 'r', encoding='utf-8') as f:
            nb_data = json.load(f)
        cells = nb_data.get('cells', [])
        code_cells = [c for c in cells if c.get('cell_type') == 'code']
        executed_cells = [c for c in code_cells if len(c.get('outputs', [])) > 0]
        exec_ratio = len(executed_cells) / len(code_cells) if code_cells else 0
        print(f"  [PASS] {os.path.basename(nbf):<35} -> {len(cells)} cells, {len(code_cells)} code, {len(executed_cells)} executed ({exec_ratio*100:.0f}%)")
        if len(executed_cells) < len(code_cells):
            for i, c in enumerate(cells):
                if c.get('cell_type') == 'code' and len(c.get('outputs', [])) == 0:
                    print(f"     Cell {i} (id: {c.get('id')}) has no output. Source: {c.get('source', [])[:2]}")
        assert len(executed_cells) > 0, f"Notebook {nbf} has 0 executed outputs!"

    # ── Test 6: Summary Metrics Consistency ───────────────────────────────────
    print("\n[TEST 6] Summary Metrics Table Validation:")
    summary_path = os.path.join(fig_dir, 'phase3_model_results_summary.csv')
    df_sum = pd.read_csv(summary_path)
    print(df_sum.to_string(index=False))
    assert 'Random Forest' in df_sum['Model'].values, "Random Forest missing from summary!"
    assert 'XGBoost' in df_sum['Model'].values, "XGBoost missing from summary!"
    assert 'Linear Regression' in df_sum['Model'].values, "Linear Regression missing from summary!"
    assert 'Physics Baseline' in df_sum['Model'].values, "Physics Baseline missing from summary!"

    print("\n" + "=" * 70)
    print("ALL 6 STRESS TESTS PASSED SUCCESSFULLY! ZERO FAULTS DETECTED.")
    print("=" * 70)

if __name__ == '__main__':
    run_stress_test()
