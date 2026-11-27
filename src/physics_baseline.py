"""
physics_baseline.py
===================
Phase 2 — Physics Baseline & Feature Engineering Module

Responsibilities:
  1. Implement the piecewise exponential atmospheric density model rho(h)
     (US Standard Atmosphere / CIRA model for LEO altitudes 100-1000 km).
  2. Implement Area-to-Mass (A/m) ratio estimation using UCS physical dimensions,
     spacecraft class proxies, and TLE B* drag parameter derivation.
  3. Implement the classical drag equation and compute semi-major axis decay rate
     (da/dt) and physics-based orbital lifetime prediction.
  4. Validate the physics-only baseline model against known decayed satellites from SATCAT.
  5. Feature engineering pipeline: transform raw merged satellite data into
     structured training (X, y) and inference feature sets.

Reference:
  - Vallado, D. A. (2013). Fundamentals of Astrodynamics and Applications.
  - King-Hele, D. (1987). Satellite Orbits in an Atmosphere: Theory and Applications.
"""

import os
import numpy as np
import pandas as pd
from typing import Tuple, Dict, Any, Union

# ─── Physical and Astrodynamical Constants ─────────────────────────────────────

EARTH_RADIUS_KM = 6371.0          # km — volumetric mean Earth radius
GM_EARTH        = 398600.4418     # km^3/s^2 — Earth gravitational parameter (mu)
STANDARD_CD     = 2.2             # Typical satellite drag coefficient in free-molecular flow
REENTRY_ALT_KM  = 120.0           # km — altitude below which orbit decays uncontrollably

# TLE B* Reference Density: rho_0 = 0.1570 kg/(m^2 * R_Earth) = ~2.461e-8 kg/m^3
BSTAR_RHO_REF_KG_M3 = 2.461e-8

# ─── US Standard Atmosphere 1976 / CIRA Segmented Scale Height Table ─────────
# Format: (h_min_km, h_max_km, h0_base_km, rho0_base_kg_m3, scale_height_H_km)
ATMOSPHERE_TABLE = [
    (100.0, 110.0, 100.0, 5.297e-7,  5.877),
    (110.0, 120.0, 110.0, 9.661e-8,  7.263),
    (120.0, 130.0, 120.0, 2.438e-8,  9.473),
    (130.0, 140.0, 130.0, 8.484e-9,  12.636),
    (140.0, 150.0, 140.0, 3.845e-9,  16.149),
    (150.0, 160.0, 150.0, 2.070e-9,  19.605),
    (160.0, 180.0, 160.0, 1.224e-9,  23.364),
    (180.0, 200.0, 180.0, 5.464e-10, 29.845),
    (200.0, 250.0, 200.0, 2.789e-10, 37.105),
    (250.0, 300.0, 250.0, 7.248e-11, 45.546),
    (300.0, 350.0, 300.0, 2.418e-11, 53.628),
    (350.0, 400.0, 350.0, 9.518e-12, 60.951),
    (400.0, 450.0, 400.0, 4.027e-12, 67.434),
    (450.0, 500.0, 450.0, 1.789e-12, 73.184),
    (500.0, 600.0, 500.0, 8.212e-13, 82.138),
    (600.0, 700.0, 600.0, 1.953e-13, 99.462),
    (700.0, 800.0, 700.0, 5.201e-14, 123.633),
    (800.0, 900.0, 800.0, 1.583e-14, 157.067),
    (900.0, 1000.0, 900.0, 5.416e-15, 203.411),
]


# ─── Step 9: Exponential Atmosphere Density Model ────────────────────────────

def atmospheric_density(altitude_km: Union[float, np.ndarray, pd.Series]) -> Union[float, np.ndarray]:
    """
    Computes upper atmospheric density rho(h) in kg/m^3 for given altitude(s) in km,
    using the piecewise exponential atmosphere model (US Standard Atmosphere).

    Formula:
        rho(h) = rho_0 * exp(-(h - h_0) / H)

    Parameters:
        altitude_km : float, np.ndarray, or pd.Series
            Orbital altitude above Earth's surface in kilometers.

    Returns:
        Density rho in kg/m^3.
    """
    is_scalar = np.isscalar(altitude_km)
    alts = np.atleast_1d(np.asarray(altitude_km, dtype=float))
    densities = np.zeros_like(alts, dtype=float)

    for h_min, h_max, h0, rho0, H in ATMOSPHERE_TABLE:
        mask = (alts >= h_min) & (alts < h_max)
        if np.any(mask):
            densities[mask] = rho0 * np.exp(-(alts[mask] - h0) / H)

    # Below 100 km (dense atmosphere)
    low_mask = alts < 100.0
    if np.any(low_mask):
        h_min, _, h0, rho0, H = ATMOSPHERE_TABLE[0]
        densities[low_mask] = rho0 * np.exp(-(np.maximum(alts[low_mask], 0.0) - h0) / H)

    # Above 1000 km (very exospheric)
    high_mask = alts >= 1000.0
    if np.any(high_mask):
        _, _, h0, rho0, H = ATMOSPHERE_TABLE[-1]
        densities[high_mask] = rho0 * np.exp(-(alts[high_mask] - h0) / H)

    return float(densities[0]) if is_scalar else densities


def get_scale_height(altitude_km: Union[float, np.ndarray, pd.Series]) -> Union[float, np.ndarray]:
    """
    Returns atmospheric scale height H (km) for the altitude bracket.
    """
    is_scalar = np.isscalar(altitude_km)
    alts = np.atleast_1d(np.asarray(altitude_km, dtype=float))
    scale_heights = np.zeros_like(alts, dtype=float)

    for h_min, h_max, _, _, H in ATMOSPHERE_TABLE:
        mask = (alts >= h_min) & (alts < h_max)
        if np.any(mask):
            scale_heights[mask] = H

    low_mask = alts < 100.0
    if np.any(low_mask):
        scale_heights[low_mask] = ATMOSPHERE_TABLE[0][4]

    high_mask = alts >= 1000.0
    if np.any(high_mask):
        scale_heights[high_mask] = ATMOSPHERE_TABLE[-1][4]

    return float(scale_heights[0]) if is_scalar else scale_heights


# ─── Step 10: Area-to-Mass (A/m) Ratio Estimation ────────────────────────────

def estimate_area_to_mass_ratio(
    bstar: Union[float, np.ndarray, pd.Series],
    mass_kg: Union[float, np.ndarray, pd.Series] = None,
    name_or_class: Union[str, np.ndarray, pd.Series] = None,
    cd: float = STANDARD_CD
) -> Union[float, np.ndarray]:
    """
    Estimates Area-to-Mass ratio (A/m in m^2/kg) using:
      1. TLE B* drag term where valid: B* = (Cd * A / 2m) * rho_ref
         => (A/m)_bstar = (2 * B*) / (Cd * rho_ref)
      2. Spacecraft mass proxy: A ≈ 0.05 * m^(2/3) => A/m ≈ 0.05 * m^(-1/3)
      3. Spacecraft classification (CubeSat: ~0.008 m^2/kg, Large bus: ~0.004 m^2/kg)
      4. Standard median fallback for LEO spacecraft (0.010 m^2/kg).

    Parameters:
        bstar : float or array-like
            B* drag term from TLE.
        mass_kg : float or array-like, optional
            Mass in kg (from UCS database).
        name_or_class : str or array-like, optional
            Satellite name or category (e.g., 'CUBESAT').
        cd : float
            Drag coefficient (default: 2.2).

    Returns:
        Estimated A/m ratio in m^2/kg.
    """
    is_scalar = np.isscalar(bstar)
    bstar_arr = np.atleast_1d(np.asarray(bstar, dtype=float))
    n = len(bstar_arr)

    # Initialize with default LEO median
    a_over_m = np.full(n, 0.010, dtype=float)

    # 1. Derive from B* when positive and physically reasonable (1e-6 to 0.1)
    bstar_valid = (bstar_arr > 1e-6) & (bstar_arr < 0.1) & np.isfinite(bstar_arr)
    if np.any(bstar_valid):
        # (A/m) = 2 * B* / (Cd * rho_ref_bstar)
        # B* in TLE is in units of 1 / Earth_radii
        # rho_ref is in kg / (m^2 * Earth_radii) = 0.1570
        # => A/m = 2 * B* / (Cd * 0.1570)
        a_m_from_bstar = (2.0 * bstar_arr[bstar_valid]) / (cd * 0.1570)
        # Clip to realistic physical bounds [0.001, 0.15] m^2/kg
        a_m_from_bstar = np.clip(a_m_from_bstar, 0.001, 0.15)
        a_over_m[bstar_valid] = a_m_from_bstar

    # 2. Derive from UCS mass if mass is known and B* was missing/zero
    if mass_kg is not None:
        mass_arr = np.atleast_1d(np.asarray(mass_kg, dtype=float))
        mass_valid = (~bstar_valid) & (mass_arr > 0) & np.isfinite(mass_arr)
        if np.any(mass_valid):
            m = mass_arr[mass_valid]
            # Empirical cross-section area: A = 0.05 * m^(2/3) => A/m = 0.05 * m^(-1/3)
            a_m_from_mass = 0.05 * np.power(m, -1.0 / 3.0)
            a_over_m[mass_valid] = np.clip(a_m_from_mass, 0.001, 0.15)

    # 3. Class-based overrides for specific names (e.g. CubeSats)
    if name_or_class is not None:
        name_arr = np.atleast_1d(np.asarray(name_or_class, dtype=str))
        cubesat_mask = (~bstar_valid) & np.char.find(np.char.upper(name_arr), "CUBE") >= 0
        if np.any(cubesat_mask):
            a_over_m[cubesat_mask] = 0.0085  # typical 3U / 1U CubeSat

    return float(a_over_m[0]) if is_scalar else a_over_m


# ─── Step 11: Drag Equation & Semi-Major Axis Decay Rate ─────────────────────

def compute_decay_rate(
    altitude_km: Union[float, np.ndarray, pd.Series],
    area_to_mass: Union[float, np.ndarray, pd.Series],
    cd: float = STANDARD_CD
) -> Union[float, np.ndarray]:
    """
    Computes the instantaneous orbit semi-major axis decay rate |da/dt| in km/day
    due to atmospheric drag for a circular or near-circular orbit.

    Equation:
        da/dt = - sqrt(GM * a) * rho(h) * Cd * (A/m)

    Parameters:
        altitude_km : float or array-like
            Orbital altitude in km.
        area_to_mass : float or array-like
            Area-to-mass ratio (A/m) in m^2/kg.
        cd : float
            Drag coefficient (default 2.2).

    Returns:
        Decay rate |da/dt| in km / day (positive scalar/array).
    """
    is_scalar = np.isscalar(altitude_km)
    alts = np.atleast_1d(np.asarray(altitude_km, dtype=float))
    am = np.atleast_1d(np.asarray(area_to_mass, dtype=float))

    # Radius in meters: r = (R_Earth + altitude) * 1000
    r_m = (EARTH_RADIUS_KM + alts) * 1000.0
    mu_m = GM_EARTH * 1e9  # m^3/s^2

    # Circular orbit speed v = sqrt(GM / r) in m/s
    v_m_s = np.sqrt(mu_m / r_m)

    # Density in kg/m^3
    rho = atmospheric_density(alts)

    # Drag deceleration: a_drag = 0.5 * rho * v^2 * Cd * (A/m) in m/s^2
    # Semi-major axis loss rate: da/dt = - 2 * (v / (GM / r)) * a_drag * v
    # Simplified standard astrodynamics form: da/dt = - v * r * rho * Cd * (A/m)
    # in meters per second:
    da_dt_m_s = - v_m_s * rho * cd * am * (r_m / np.sqrt(r_m / mu_m) / np.sqrt(mu_m))
    # Direct formulation: da/dt = - sqrt(mu * r) * rho * Cd * (A/m) (in m/s)
    da_dt_m_s = - np.sqrt(mu_m * r_m) * rho * cd * am

    # Convert m/s -> km/day:
    # (m / s) * (86,400 s / day) / (1,000 m / km)
    da_dt_km_day = np.abs(da_dt_m_s) * 86.4

    return float(da_dt_km_day[0]) if is_scalar else da_dt_km_day


def predict_physics_lifetime(
    altitude_km: Union[float, np.ndarray, pd.Series],
    area_to_mass: Union[float, np.ndarray, pd.Series],
    reentry_altitude_km: float = REENTRY_ALT_KM,
    cd: float = STANDARD_CD,
    max_days: float = 18250.0  # 50 years max cap
) -> Union[float, np.ndarray]:
    """
    Predicts orbital lifetime (in days) using analytical King-Hele integration
    of the exponential drag equation down to reentry altitude (~120 km).

    Analytical approximation:
        tau ≈ H / |da/dt|
    where H is scale height. Because atmospheric density increases exponentially,
    over 70% of remaining orbital lifetime is spent in the very first scale height!

    Parameters:
        altitude_km : float or array-like
            Current orbital altitude in km.
        area_to_mass : float or array-like
            Area-to-mass ratio in m^2/kg.
        reentry_altitude_km : float
            Threshold altitude for atmospheric burnout (default: 120 km).
        cd : float
            Satellite drag coefficient (default: 2.2).
        max_days : float
            Maximum lifetime cap in days (default: 50 years = 18,250 days).

    Returns:
        Estimated lifetime in days.
    """
    is_scalar = np.isscalar(altitude_km)
    alts = np.atleast_1d(np.asarray(altitude_km, dtype=float))
    am = np.atleast_1d(np.asarray(area_to_mass, dtype=float))

    decay_rate = compute_decay_rate(alts, am, cd=cd)
    scale_h = get_scale_height(alts)

    # First-principles analytical decay time:
    # tau = H / |da/dt|
    # When alt <= reentry_alt, lifetime is 0
    with np.errstate(divide='ignore', invalid='ignore'):
        lifetimes = np.where(
            alts <= reentry_altitude_km,
            0.0,
            scale_h / np.maximum(decay_rate, 1e-12)
        )

    # Cap at max_days for satellites high in LEO where decay takes decades
    lifetimes = np.clip(lifetimes, 0.0, max_days)

    return float(lifetimes[0]) if is_scalar else lifetimes


# ─── Step 13: Validation Against Known Decayed Satellites ─────────────────────

def validate_physics_baseline(df: pd.DataFrame, top_n: int = 5) -> Dict[str, Any]:
    """
    Validates the physics-only baseline model against real decayed satellites
    that have ground-truth 'actual_days_remaining' in the dataset.

    Parameters:
        df : pd.DataFrame
            Merged satellite dataframe.
        top_n : int
            Number of example satellites to inspect in detail.

    Returns:
        Dictionary with validation metrics (RMSE, MAE, R^2) and comparison sample.
    """
    # Filter decayed satellites with valid altitude and ground-truth lifetime
    decayed = df[df['is_decayed'] == True].copy()
    valid = decayed[
        (decayed['actual_days_remaining'].notna()) &
        (decayed['actual_days_remaining'] > 0) &
        (decayed['mean_altitude_km'].notna()) &
        (decayed['mean_altitude_km'] > 120) &
        (decayed['mean_altitude_km'] < 800)
    ].copy()

    if len(valid) == 0:
        return {"error": "No valid decayed satellites found for validation."}

    # Ensure area_to_mass is computed
    if 'area_to_mass' not in valid.columns:
        valid['area_to_mass'] = estimate_area_to_mass_ratio(
            bstar=valid.get('bstar', 0.0),
            mass_kg=valid.get('launch_mass_kg', None),
            name_or_class=valid.get('name', None)
        )

    # Predict lifetime with physics baseline
    valid['physics_pred_days'] = predict_physics_lifetime(
        altitude_km=valid['mean_altitude_km'],
        area_to_mass=valid['area_to_mass']
    )

    y_true = valid['actual_days_remaining'].values
    y_pred = valid['physics_pred_days'].values

    # Compute regression metrics
    mae = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    ss_res = np.sum((y_true - y_pred) ** 2)
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

    # Select top_n representative samples
    sample_cols = [
        col for col in ['norad_id', 'name', 'mean_altitude_km', 'area_to_mass',
                        'actual_days_remaining', 'physics_pred_days']
        if col in valid.columns
    ]
    sample_df = valid[sample_cols].head(top_n).copy()
    sample_df['error_days'] = sample_df['physics_pred_days'] - sample_df['actual_days_remaining']

    return {
        "num_validated_satellites": len(valid),
        "mae_days": float(mae),
        "rmse_days": float(rmse),
        "r2_score": float(r2),
        "sample_comparisons": sample_df
    }


# ─── Step 15: Feature Engineering Pipeline ───────────────────────────────────

def build_feature_dataset(
    input_path: str = "data/processed/merged_satellite_data.csv",
    output_train_path: str = "data/processed/features_train.csv",
    output_inference_path: str = "data/processed/features_inference.csv"
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    End-to-end Phase 2 feature engineering pipeline:
      1. Loads raw merged satellite data from Phase 1.
      2. Computes the engineered Area-to-Mass ratio (A/m).
      3. Computes the physics-only baseline predicted lifetime and decay rate.
      4. Cleans and extracts the feature matrix X and target y.
      5. Separates into:
         - Training set (decayed satellites with ground-truth y = actual_days_remaining).
         - Inference set (active satellites to predict remaining lifetime on).
      6. Saves the engineered datasets to disk.

    Returns:
        (df_train, df_inference)
    """
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input file not found at: {input_path}")

    print(f"Loading merged dataset from {input_path}...")
    df = pd.read_csv(input_path)

    # 1. Clean orbital features
    df['mean_altitude_km'] = pd.to_numeric(df.get('mean_altitude_km'), errors='coerce')
    df['perigee_km'] = pd.to_numeric(df.get('perigee_km'), errors='coerce')
    df['apogee_km'] = pd.to_numeric(df.get('apogee_km'), errors='coerce')
    df['inclination_deg'] = pd.to_numeric(df.get('inclination_deg'), errors='coerce')
    df['eccentricity'] = pd.to_numeric(df.get('eccentricity'), errors='coerce').fillna(0.0)
    df['mean_motion'] = pd.to_numeric(df.get('mean_motion'), errors='coerce')
    df['bstar'] = pd.to_numeric(df.get('bstar'), errors='coerce').fillna(0.0)
    df['launch_mass_kg'] = pd.to_numeric(df.get('launch_mass_kg'), errors='coerce')

    # Fill mean_altitude_km from perigee & apogee if missing
    missing_alt = df['mean_altitude_km'].isna()
    if missing_alt.any():
        df.loc[missing_alt, 'mean_altitude_km'] = (
            df.loc[missing_alt, 'perigee_km'] + df.loc[missing_alt, 'apogee_km']
        ) / 2.0

    # 2. Step 10: Compute Area-to-Mass ratio
    df['area_to_mass'] = estimate_area_to_mass_ratio(
        bstar=df['bstar'],
        mass_kg=df['launch_mass_kg'],
        name_or_class=df.get('name', None)
    )

    # 3. Step 9 & 11: Atmospheric density and physics decay rate
    df['atmospheric_density_kg_m3'] = atmospheric_density(df['mean_altitude_km'])
    df['decay_rate_km_day'] = compute_decay_rate(
        altitude_km=df['mean_altitude_km'],
        area_to_mass=df['area_to_mass']
    )

    # 4. Step 11: Physics baseline prediction (tau_physics)
    df['physics_predicted_days'] = predict_physics_lifetime(
        altitude_km=df['mean_altitude_km'],
        area_to_mass=df['area_to_mass']
    )

    # Core feature set columns for modeling
    feature_cols = [
        'norad_id', 'name', 'is_decayed',
        # Orbital parameters
        'mean_altitude_km', 'perigee_km', 'apogee_km',
        'inclination_deg', 'eccentricity', 'mean_motion',
        # Physics & drag features
        'bstar', 'area_to_mass', 'atmospheric_density_kg_m3', 'decay_rate_km_day',
        # Physical satellite metadata
        'launch_mass_kg',
        # Physics baseline prediction benchmark
        'physics_predicted_days',
        # Target label
        'actual_days_remaining'
    ]
    present_cols = [c for c in feature_cols if c in df.columns]
    feature_df = df[present_cols].copy()

    # Split into Train (Decayed satellites with actual labels) and Inference (Active satellites)
    df_train = feature_df[
        (feature_df['is_decayed'] == True) &
        (feature_df['actual_days_remaining'].notna()) &
        (feature_df['actual_days_remaining'] > 0) &
        (feature_df['mean_altitude_km'].notna()) &
        (feature_df['mean_altitude_km'] > 120)
    ].copy()

    df_inference = feature_df[feature_df['is_decayed'] == False].copy()

    # Save to disk
    os.makedirs(os.path.dirname(output_train_path), exist_ok=True)
    df_train.to_csv(output_train_path, index=False)
    df_inference.to_csv(output_inference_path, index=False)

    print(f"Features engineered successfully!")
    print(f" - Training set (Decayed ground truth): {df_train.shape} saved to {output_train_path}")
    print(f" - Inference set (Active satellites):  {df_inference.shape} saved to {output_inference_path}")

    return df_train, df_inference


if __name__ == "__main__":
    df_train, df_inf = build_feature_dataset()
    val_results = validate_physics_baseline(df_train, top_n=5)
    print("\nPhysics Baseline Validation on Historical Decays:")
    print(f"Satellites evaluated: {val_results['num_validated_satellites']}")
    print(f"Physics Baseline MAE:  {val_results['mae_days']:.2f} days")
    print(f"Physics Baseline RMSE: {val_results['rmse_days']:.2f} days")
    print(f"Physics Baseline R^2:  {val_results['r2_score']:.4f}")
    print("\nSample Comparisons:")
    print(val_results['sample_comparisons'])

