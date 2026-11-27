"""
ml_models.py
============
Phase 3 -- Machine Learning Models Module

Responsibilities:
  1. Train and evaluate three models on historical satellite decay data:
       a. Linear Regression (baseline linear model)
       b. Random Forest Regressor (ensemble, non-linear)
       c. XGBoost Regressor (gradient boosted trees, best performer)
  2. Perform train/test split with reproducible seeds.
  3. Evaluate all models with MAE, RMSE, and R2 metrics.
  4. Compare ML models against the Phase 2 physics-only baseline.
  5. Run feature importance analysis (for tree-based models).
  6. Generate predictions on active satellite inference set.
  7. Export all results and predictions for Phase 3 notebook and report.

References:
  - Pedregosa et al. (2011). Scikit-learn: Machine Learning in Python.
  - Chen & Guestrin (2016). XGBoost: A Scalable Tree Boosting System.
"""

import os
import sys
import numpy as np
import pandas as pd

# Safe stdout handling for Windows terminals
if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

import matplotlib
matplotlib.use('Agg')   # non-interactive backend -- safe for script execution
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
import joblib

try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("[WARNING] XGBoost not installed -- XGB model will be skipped.")

# --- Configuration -------------------------------------------------------------

RANDOM_STATE = 42
TEST_SIZE    = 0.20      # 20% held-out test set
CV_FOLDS     = 5         # 5-fold cross-validation

# Feature columns used for ML training (X matrix)
FEATURE_COLS = [
    'mean_altitude_km',
    'perigee_km',
    'apogee_km',
    'inclination_deg',
    'eccentricity',
    'mean_motion',
    'bstar',
    'area_to_mass',
    'atmospheric_density_kg_m3',
    'decay_rate_km_day',
    'launch_mass_kg',
    'physics_predicted_days',
]

TARGET_COL = 'actual_days_remaining'


# --- Data Loading & Preprocessing ----------------------------------------------

def load_and_prepare(
    train_path: str = "data/processed/features_train.csv",
    inference_path: str = "data/processed/features_inference.csv"
):
    """
    Loads the Phase 2 feature-engineered datasets. If they don't exist yet,
    runs the Phase 2 pipeline automatically on the raw merged CSV.

    Returns:
        df_train       - Full training dataframe
        df_inference   - Full inference (active satellites) dataframe
        X_train_split  - Training features (80%)
        X_test_split   - Test features (20%)
        y_train_split  - Training labels (80%)
        y_test_split   - Test labels (20%)
        feature_names  - List of feature column names used
    """
    if not os.path.exists(train_path) or not os.path.exists(inference_path):
        print("[INFO] Phase 2 feature files not found. Running Phase 2 pipeline first...")
        script_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(script_dir)
        sys.path.insert(0, project_root)
        from src.physics_baseline import build_feature_dataset
        merged_path = os.path.join(project_root, "data", "processed", "merged_satellite_data.csv")
        build_feature_dataset(
            input_path=merged_path,
            output_train_path=os.path.join(project_root, "data", "processed", "features_train.csv"),
            output_inference_path=os.path.join(project_root, "data", "processed", "features_inference.csv")
        )

    print(f"[INFO] Loading training data from {train_path}...")
    df_train = pd.read_csv(train_path)

    print(f"[INFO] Loading inference data from {inference_path}...")
    df_inf = pd.read_csv(inference_path)

    # Select available feature columns
    avail_features = [c for c in FEATURE_COLS if c in df_train.columns]
    missing = [c for c in FEATURE_COLS if c not in df_train.columns]
    if missing:
        print(f"[WARNING] Features not found in training data, will be skipped: {missing}")

    # Subset & drop rows with NaN in target or features
    cols_needed = avail_features + [TARGET_COL]
    df_model = df_train[cols_needed].copy()
    before = len(df_model)
    df_model.dropna(subset=[TARGET_COL], inplace=True)

    # Fill NaN feature values with column medians
    for col in avail_features:
        median_val = df_model[col].median()
        if pd.isna(median_val):
            median_val = 0.0
        df_model[col] = df_model[col].fillna(median_val)

    after = len(df_model)
    print(f"[INFO] Training samples: {before} raw -> {after} after cleaning")

    X = df_model[avail_features].values
    y = df_model[TARGET_COL].values

    # Train / test split
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    print(f"[INFO] Train/Test split: {len(X_tr)} train | {len(X_te)} test")

    return df_train, df_inf, X_tr, X_te, y_tr, y_te, avail_features


# --- Model Definitions ---------------------------------------------------------

def build_models():
    """
    Returns a dict of named untrained model pipelines.
    Each pipeline includes SimpleImputer -> StandardScaler (where needed) -> Regressor.
    """
    models = {}

    # 1. Linear Regression (Ridge to prevent numerical collinearity issues)
    models['Linear Regression'] = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('model', Ridge(alpha=1.0))
    ])

    # 2. Random Forest
    models['Random Forest'] = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('model', RandomForestRegressor(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=-1
        ))
    ])

    # 3. Gradient Boosted Trees (XGBoost if available, else sklearn fallback)
    if XGBOOST_AVAILABLE:
        models['XGBoost'] = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('model', XGBRegressor(
                n_estimators=300,
                learning_rate=0.05,
                max_depth=6,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.1,
                reg_lambda=1.0,
                random_state=RANDOM_STATE,
                n_jobs=-1,
                verbosity=0
            ))
        ])
    else:
        models['Gradient Boosting'] = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('model', GradientBoostingRegressor(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=5,
                random_state=RANDOM_STATE
            ))
        ])

    return models


# --- Training & Evaluation -----------------------------------------------------

def evaluate_model(name, model, X_tr, X_te, y_tr, y_te):
    """
    Trains a single model and returns a results dict with
    train metrics, test metrics, and fitted model.
    """
    print(f"\n[TRAIN] Fitting {name}...")
    model.fit(X_tr, y_tr)

    y_pred_tr = model.predict(X_tr)
    y_pred_te = model.predict(X_te)

    # Clip predictions to non-negative (lifetime cannot be negative)
    y_pred_tr = np.clip(y_pred_tr, 0, None)
    y_pred_te = np.clip(y_pred_te, 0, None)

    results = {
        'model': model,
        'name': name,
        # Train metrics
        'train_mae':  float(mean_absolute_error(y_tr, y_pred_tr)),
        'train_rmse': float(np.sqrt(mean_squared_error(y_tr, y_pred_tr))),
        'train_r2':   float(r2_score(y_tr, y_pred_tr)),
        # Test metrics
        'test_mae':   float(mean_absolute_error(y_te, y_pred_te)),
        'test_rmse':  float(np.sqrt(mean_squared_error(y_te, y_pred_te))),
        'test_r2':    float(r2_score(y_te, y_pred_te)),
        # Predictions for plotting
        'y_pred_test': y_pred_te,
        'y_true_test': y_te,
    }

    print(f"  Test  -> MAE: {results['test_mae']:.1f} d | RMSE: {results['test_rmse']:.1f} d | R2: {results['test_r2']:.4f}")
    return results


def run_cross_validation(name, model, X_tr, y_tr):
    """5-fold CV on train set. Returns mean/std R2."""
    kf = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(model, X_tr, y_tr, cv=kf, scoring='r2', n_jobs=-1)
    print(f"  CV R2 ({CV_FOLDS}-fold): {scores.mean():.4f} +/- {scores.std():.4f}")
    return float(scores.mean()), float(scores.std())


def physics_baseline_metrics(y_true, y_physics):
    """Compute metrics for physics-only baseline predictions."""
    y_physics_clipped = np.clip(np.asarray(y_physics, dtype=float), 0, None)
    return {
        'name': 'Physics Baseline',
        'test_mae':  float(mean_absolute_error(y_true, y_physics_clipped)),
        'test_rmse': float(np.sqrt(mean_squared_error(y_true, y_physics_clipped))),
        'test_r2':   float(r2_score(y_true, y_physics_clipped)),
        'y_pred_test': y_physics_clipped,
        'y_true_test': y_true,
    }


# --- Feature Importance --------------------------------------------------------

def get_feature_importance(model, feature_names):
    """
    Extracts feature importances from tree-based models.
    Returns sorted DataFrame of features by importance.
    """
    actual_model = model
    if hasattr(model, 'named_steps'):
        actual_model = model.named_steps.get('model', model)

    if hasattr(actual_model, 'feature_importances_'):
        importances = actual_model.feature_importances_
    elif hasattr(actual_model, 'coef_'):
        importances = np.abs(actual_model.coef_)
    else:
        return None

    df_imp = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values('importance', ascending=False).reset_index(drop=True)

    return df_imp


# --- Inference on Active Satellites --------------------------------------------

def predict_active_satellites(best_model, df_inf, feature_names):
    """
    Runs the best-performing ML model on active (currently orbiting) satellites
    to predict their estimated remaining orbital lifetime in days.

    Returns DataFrame with satellite identifiers + predictions.
    """
    avail = [f for f in feature_names if f in df_inf.columns]
    df_pred = df_inf[['norad_id', 'name', 'mean_altitude_km', 'perigee_km',
                       'apogee_km', 'inclination_deg', 'physics_predicted_days']].copy()

    X_inf = df_inf[avail].copy()
    for col in avail:
        med_val = X_inf[col].median()
        if pd.isna(med_val):
            med_val = 0.0
        X_inf[col] = X_inf[col].fillna(med_val)

    preds = best_model.predict(X_inf.values)
    preds = np.clip(preds, 0, None)

    df_pred['ml_predicted_days'] = preds
    df_pred['ml_predicted_years'] = (preds / 365.25).round(2)
    df_pred['physics_predicted_years'] = (
        pd.to_numeric(df_pred['physics_predicted_days'], errors='coerce') / 365.25
    ).round(2)

    df_pred.sort_values('ml_predicted_days', inplace=True)
    df_pred.reset_index(drop=True, inplace=True)

    return df_pred


# --- Plotting Functions --------------------------------------------------------

def plot_model_comparison(all_results, fig_dir):
    """Bar chart comparing MAE, RMSE, R2 across all models."""
    model_names = [r['name'] for r in all_results]
    maes  = [r['test_mae']  for r in all_results]
    rmses = [r['test_rmse'] for r in all_results]
    r2s   = [r['test_r2']   for r in all_results]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    colors = sns.color_palette('muted', len(model_names))

    # MAE
    bars = axes[0].bar(model_names, maes, color=colors, edgecolor='black', linewidth=0.7)
    axes[0].set_title('Test MAE (Lower = Better)', fontweight='bold')
    axes[0].set_ylabel('MAE (Days)')
    axes[0].set_xticks(range(len(model_names)))
    axes[0].set_xticklabels(model_names, rotation=15, ha='right')
    for bar, v in zip(bars, maes):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                     f'{v:.0f}', ha='center', va='bottom', fontsize=9)

    # RMSE
    bars = axes[1].bar(model_names, rmses, color=colors, edgecolor='black', linewidth=0.7)
    axes[1].set_title('Test RMSE (Lower = Better)', fontweight='bold')
    axes[1].set_ylabel('RMSE (Days)')
    axes[1].set_xticks(range(len(model_names)))
    axes[1].set_xticklabels(model_names, rotation=15, ha='right')
    for bar, v in zip(bars, rmses):
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                     f'{v:.0f}', ha='center', va='bottom', fontsize=9)

    # R2
    bars = axes[2].bar(model_names, r2s, color=colors, edgecolor='black', linewidth=0.7)
    axes[2].set_title('Test R2 Score (Higher = Better)', fontweight='bold')
    axes[2].set_ylabel('R2 Score')
    axes[2].set_ylim(min(0, min(r2s) - 0.05), 1.05)
    axes[2].axhline(y=0, color='gray', linestyle='--', linewidth=0.8)
    axes[2].set_xticks(range(len(model_names)))
    axes[2].set_xticklabels(model_names, rotation=15, ha='right')
    for bar, v in zip(bars, r2s):
        axes[2].text(bar.get_x() + bar.get_width()/2, max(v + 0.01, 0.01),
                     f'{v:.3f}', ha='center', va='bottom', fontsize=9)

    plt.suptitle('Phase 3: ML Model vs Physics Baseline -- Performance Comparison',
                 fontsize=13, fontweight='bold', y=1.01)
    plt.tight_layout()
    out = os.path.join(fig_dir, 'phase3_model_comparison.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[PLOT] Saved: {out}")


def plot_actual_vs_predicted(result, fig_dir):
    """Scatter of actual vs predicted lifetime for one model."""
    y_true = result['y_true_test']
    y_pred = result['y_pred_test']
    name   = result['name']

    cap = np.percentile(np.concatenate([y_true, y_pred]), 95)
    cap = max(cap, 500)

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(y_true, y_pred, alpha=0.45, s=30, color='steelblue', edgecolors='none')
    ax.plot([0, cap], [0, cap], 'r--', lw=2, label='Perfect 1:1')
    ax.set_xlim(0, cap)
    ax.set_ylim(0, cap)
    ax.set_title(f'{name}: Actual vs Predicted Orbital Lifetime', fontweight='bold')
    ax.set_xlabel('Actual Lifetime (Days, Ground Truth)')
    ax.set_ylabel('Predicted Lifetime (Days)')

    r2 = result['test_r2']
    mae = result['test_mae']
    ax.text(0.05, 0.92, f'R2 = {r2:.4f}\nMAE = {mae:.0f} days',
            transform=ax.transAxes, fontsize=11,
            bbox=dict(boxstyle='round,pad=0.4', fc='white', alpha=0.8))
    ax.legend()
    plt.tight_layout()

    safe_name = name.lower().replace(' ', '_')
    out = os.path.join(fig_dir, f'phase3_actual_vs_pred_{safe_name}.png')
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"[PLOT] Saved: {out}")


def plot_residuals(result, fig_dir):
    """Residual distribution plot."""
    residuals = result['y_pred_test'] - result['y_true_test']
    name = result['name']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # Residual scatter
    ax1.scatter(result['y_pred_test'], residuals, alpha=0.4, s=25, color='darkorange')
    ax1.axhline(0, color='red', linewidth=1.5, linestyle='--')
    ax1.set_title(f'{name}: Residuals vs Predicted', fontweight='bold')
    ax1.set_xlabel('Predicted Lifetime (Days)')
    ax1.set_ylabel('Residual = Predicted - Actual (Days)')

    # Residual histogram
    ax2.hist(residuals, bins=40, color='darkorange', edgecolor='black', linewidth=0.5, alpha=0.8)
    ax2.axvline(0, color='red', linewidth=1.5, linestyle='--')
    ax2.axvline(np.mean(residuals), color='navy', linewidth=1.5,
                label=f'Mean = {np.mean(residuals):.0f} d')
    ax2.set_title(f'{name}: Residual Distribution', fontweight='bold')
    ax2.set_xlabel('Residual (Days)')
    ax2.set_ylabel('Count')
    ax2.legend()

    plt.tight_layout()
    safe_name = name.lower().replace(' ', '_')
    out = os.path.join(fig_dir, f'phase3_residuals_{safe_name}.png')
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"[PLOT] Saved: {out}")


def plot_feature_importance(df_imp, model_name, fig_dir):
    """Horizontal bar chart of feature importances."""
    if df_imp is None or len(df_imp) == 0:
        return

    top = df_imp.head(12)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.barh(top['feature'][::-1], top['importance'][::-1],
            color=sns.color_palette('Blues_d', len(top)), edgecolor='black', linewidth=0.5)
    ax.set_title(f'{model_name}: Feature Importances', fontweight='bold')
    ax.set_xlabel('Importance Score')
    plt.tight_layout()

    safe_name = model_name.lower().replace(' ', '_')
    out = os.path.join(fig_dir, f'phase3_feature_importance_{safe_name}.png')
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"[PLOT] Saved: {out}")


def plot_inference_predictions(df_pred, fig_dir, top_n=40):
    """Horizontal bar chart of top-N shortest-remaining-life active satellites."""
    df_plot = df_pred.head(top_n).copy()
    labels = df_plot['name'].str[:25].tolist()

    fig, ax = plt.subplots(figsize=(11, max(6, top_n * 0.22)))
    ax.barh(
        range(len(df_plot)),
        df_plot['ml_predicted_days'],
        color='crimson', alpha=0.75, edgecolor='black', linewidth=0.5
    )
    ax.set_yticks(range(len(df_plot)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel('ML-Predicted Remaining Lifetime (Days)')
    ax.set_title(f'Top {top_n} Active Satellites with Shortest Predicted Remaining Lifetime',
                 fontweight='bold')
    plt.tight_layout()
    out = os.path.join(fig_dir, 'phase3_active_satellite_predictions.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[PLOT] Saved: {out}")


# --- Main Pipeline -------------------------------------------------------------

def run_phase3_pipeline(
    train_path: str = "data/processed/features_train.csv",
    inference_path: str = "data/processed/features_inference.csv",
    fig_dir: str = "reports/figures",
    models_dir: str = "models"
):
    """
    Full Phase 3 pipeline:
      1. Load & prepare data
      2. Train all ML models
      3. Cross-validate
      4. Compare vs physics baseline
      5. Plot all visualisations
      6. Predict active satellites
      7. Save models and results CSV
    """
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)
    sns.set_theme(style='darkgrid', palette='muted')

    # 1. Load Data
    df_train, df_inf, X_tr, X_te, y_tr, y_te, feature_names = load_and_prepare(
        train_path=train_path,
        inference_path=inference_path
    )

    # 2. Physics Baseline on Test Set
    df_model = df_train[[c for c in FEATURE_COLS if c in df_train.columns] + [TARGET_COL]].copy()
    df_model.dropna(subset=[TARGET_COL], inplace=True)
    for col in feature_names:
        if df_model[col].isna().any():
            df_model[col].fillna(df_model[col].median(), inplace=True)

    X_all = df_model[feature_names].values
    y_all = df_model[TARGET_COL].values
    _, X_te_check, _, y_te_check = train_test_split(
        X_all, y_all, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    if 'physics_predicted_days' in df_model.columns:
        _, _, _, y_physics_te = train_test_split(
            X_all, df_model['physics_predicted_days'].values,
            test_size=TEST_SIZE, random_state=RANDOM_STATE
        )
    else:
        y_physics_te = np.zeros_like(y_te_check)

    physics_result = physics_baseline_metrics(y_te, y_physics_te)

    # 3. Train ML Models
    models = build_models()
    all_results = [physics_result]
    cv_records = {}
    best_r2 = physics_result['test_r2']
    best_result = physics_result
    best_model = None

    for model_name, model in models.items():
        result = evaluate_model(model_name, model, X_tr, X_te, y_tr, y_te)
        cv_mean, cv_std = run_cross_validation(model_name, model, X_tr, y_tr)
        result['cv_r2_mean'] = cv_mean
        result['cv_r2_std']  = cv_std
        all_results.append(result)
        cv_records[model_name] = (cv_mean, cv_std)

        if result['test_r2'] > best_r2:
            best_r2 = result['test_r2']
            best_result = result
            best_model = model

        # Save per-model plots
        plot_actual_vs_predicted(result, fig_dir)
        plot_residuals(result, fig_dir)

        # Feature importance
        df_imp = get_feature_importance(model, feature_names)
        if df_imp is not None:
            plot_feature_importance(df_imp, model_name, fig_dir)
            df_imp.to_csv(
                os.path.join(fig_dir, f'phase3_feature_importance_{model_name.lower().replace(" ", "_")}.csv'),
                index=False
            )

        # Save model to disk
        model_path = os.path.join(models_dir, f'{model_name.lower().replace(" ", "_")}.pkl')
        joblib.dump(model, model_path)
        print(f"  [SAVE] Model saved: {model_path}")

    # 4. Comparison Bar Chart
    plot_model_comparison(all_results, fig_dir)

    # 5. Print Summary Table
    print("\n" + "=" * 70)
    print("PHASE 3: MODEL PERFORMANCE SUMMARY")
    print("=" * 70)
    header = f"{'Model':<25} {'Test MAE':>10} {'Test RMSE':>11} {'Test R2':>9}"
    print(header)
    print("-" * 70)
    for r in all_results:
        marker = " [BEST]" if r['name'] == best_result['name'] else ""
        print(f"{r['name']:<25} {r['test_mae']:>9.1f}d {r['test_rmse']:>10.1f}d {r['test_r2']:>9.4f}{marker}")
    print("=" * 70)
    print(f"Best model: {best_result['name']} (R2 = {best_result['test_r2']:.4f})")

    # 6. Summary CSV
    results_df = pd.DataFrame([
        {
            'Model': r['name'],
            'Test_MAE_days': round(r['test_mae'], 2),
            'Test_RMSE_days': round(r['test_rmse'], 2),
            'Test_R2': round(r['test_r2'], 5),
            'CV_R2_Mean': round(r.get('cv_r2_mean', float('nan')), 5),
            'CV_R2_Std':  round(r.get('cv_r2_std', float('nan')), 5),
        }
        for r in all_results
    ])
    results_path = os.path.join(fig_dir, 'phase3_model_results_summary.csv')
    results_df.to_csv(results_path, index=False)
    print(f"\n[SAVE] Results table: {results_path}")

    # 7. Active Satellite Predictions
    if best_model is not None and len(df_inf) > 0:
        print(f"\n[PREDICT] Running inference on {len(df_inf)} active satellites with {best_result['name']}...")
        df_predictions = predict_active_satellites(best_model, df_inf, feature_names)
        pred_path = os.path.join("data", "processed", "phase3_active_predictions.csv")
        df_predictions.to_csv(pred_path, index=False)
        print(f"[SAVE] Active satellite predictions: {pred_path}")
        print("\nTop 10 satellites with shortest predicted remaining lifetime:")
        print(df_predictions[['name', 'mean_altitude_km', 'ml_predicted_days', 'ml_predicted_years']].head(10).to_string(index=False))
        plot_inference_predictions(df_predictions, fig_dir, top_n=min(40, len(df_predictions)))
    else:
        df_predictions = pd.DataFrame()

    return all_results, best_result, df_predictions


# --- Entry Point ---------------------------------------------------------------

if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    os.chdir(project_root)

    run_phase3_pipeline(
        train_path="data/processed/features_train.csv",
        inference_path="data/processed/features_inference.csv",
        fig_dir="reports/figures",
        models_dir="models"
    )
