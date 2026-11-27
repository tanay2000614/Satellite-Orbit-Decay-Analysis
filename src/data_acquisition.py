"""
data_acquisition.py
===================
Phase 1 — Data Acquisition Module

Responsibilities:
  1. Pull Two-Line Element (TLE) sets from CelesTrak for ACTIVE LEO satellites
     using valid modern gp.php endpoints (no SOCRATES collision warning URLs).
  2. Download CelesTrak SATCAT (Satellite Catalog) containing 70,000+ objects
     including ~34,000 confirmed DECAYED LEO satellites with actual decay dates
     and orbital parameters — this provides the ground-truth training labels y.
  3. Parse active TLEs with Skyfield / SGP4 to compute orbital features:
     altitude, perigee, apogee, inclination, eccentricity, mean motion, B* drag.
  4. Process historical decayed satellites into the training feature format.
  5. Download and clean the UCS Satellite Database (physical metadata: mass, lifetime).
  6. Merge orbital features, physical metadata, and ground truth decay labels on NORAD ID.
  7. Save the final consolidated dataset to data/processed/merged_satellite_data.csv.

Usage (from project root):
    python -m src.data_acquisition
"""

import os
import time
import datetime
import requests
import pandas as pd
import numpy as np
from skyfield.api import load, EarthSatellite

# ─── Constants ────────────────────────────────────────────────────────────────

EARTH_RADIUS_KM = 6371.0          # km — converts semi-major axis to altitude
GM              = 398600.4418     # km³/s² — Earth's gravitational parameter

# ─── CelesTrak Modern Endpoints ──────────────────────────────────────────────
# NOTE: SOCRATES is a collision-warning tool. We use CelesTrak gp.php endpoints.
CELESTRAK_TLE_GROUPS = {
    "stations": "https://celestrak.org/NORAD/elements/gp.php?GROUP=stations&FORMAT=TLE",
    "cubesats": "https://celestrak.org/NORAD/elements/gp.php?GROUP=cubesat&FORMAT=TLE",
    "weather":  "https://celestrak.org/NORAD/elements/gp.php?GROUP=weather&FORMAT=TLE",
    "iridium":  "https://celestrak.org/NORAD/elements/gp.php?GROUP=iridium-NEXT&FORMAT=TLE",
    "science":  "https://celestrak.org/NORAD/elements/gp.php?GROUP=science&FORMAT=TLE",
    "visual":   "https://celestrak.org/NORAD/elements/gp.php?GROUP=visual&FORMAT=TLE",
}

# Single TLE query by NORAD ID
CELESTRAK_BY_NORAD = "https://celestrak.org/NORAD/elements/gp.php?CATNR={norad_id}&FORMAT=TLE"

# Official CelesTrak Satellite Catalog (SATCAT) — includes all decayed objects
SATCAT_URL = "https://celestrak.org/pub/satcat.csv"

# UCS Satellite Database official direct download links
UCS_XLSX_URL = "https://www.ucsusa.org/media/11492"
UCS_TXT_URL  = "https://www.ucsusa.org/media/11493"

# ─── Active TLE Fetching ──────────────────────────────────────────────────────

def fetch_tles_from_celestrak(
    url: str,
    save_path: str | None = None,
    timeout: int = 30,
) -> list[tuple[str, str, str]]:
    """
    Fetch a CelesTrak TLE endpoint and return (name, line1, line2) tuples.
    """
    print(f"  GET {url}")
    headers = {"User-Agent": "SatelliteDecayAnalysis/1.0"}
    r = requests.get(url, headers=headers, timeout=timeout)
    r.raise_for_status()
    raw = r.text.strip()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, "w", encoding="utf-8") as f:
            f.write(raw)

    return _parse_tle_text(raw)


def fetch_tle_by_norad_id(
    norad_id: int,
    timeout: int = 30,
) -> tuple[str, str, str] | None:
    """
    Fetch a single satellite's live TLE from CelesTrak by NORAD catalog ID.
    Returns (name, line1, line2) or None if not found / network error.
    """
    url = CELESTRAK_BY_NORAD.format(norad_id=norad_id)
    try:
        tles = fetch_tles_from_celestrak(url, timeout=timeout)
        return tles[0] if tles else None
    except Exception as exc:
        print(f"  Could not fetch NORAD {norad_id}: {exc}")
        return None


def _parse_tle_text(text: str) -> list[tuple[str, str, str]]:
    """
    Parse raw 3-line TLE text blocks into (name, line1, line2) tuples.
    Validates line headers and strips formatting whitespace.
    """
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    satellites = []
    i = 0
    while i < len(lines) - 2:
        name  = lines[i]
        line1 = lines[i + 1]
        line2 = lines[i + 2]
        if line1.startswith("1 ") and line2.startswith("2 "):
            satellites.append((name, line1, line2))
            i += 3
        else:
            i += 1
    return satellites


def fetch_all_celestrak_groups(
    groups: dict[str, str] | None = None,
    raw_dir: str = "data/raw",
    max_satellites: int = 500,
    delay_seconds: float = 1.0,
) -> list[tuple[str, str, str]]:
    """
    Pull TLE data across CelesTrak groups, deduplicating by NORAD ID.
    """
    if groups is None:
        groups = CELESTRAK_TLE_GROUPS

    seen: dict[str, tuple] = {}

    for label, url in groups.items():
        save_path = os.path.join(raw_dir, f"tles_{label}.txt")
        try:
            tles = fetch_tles_from_celestrak(url, save_path=save_path)
            added = 0
            for name, l1, l2 in tles:
                nid = l1[2:7].strip()
                if nid not in seen:
                    seen[nid] = (name, l1, l2)
                    added += 1
            print(f"  [{label}] {len(tles)} TLEs fetched, {added} new unique.")
        except Exception as exc:
            print(f"  [{label}] FAILED -- {exc}")

        if len(seen) >= max_satellites:
            break
        time.sleep(delay_seconds)

    result = list(seen.values())[:max_satellites]
    print(f"\nTotal unique active TLEs collected: {len(result)}")
    return result


# ─── Skyfield TLE Parsing ────────────────────────────────────────────────────

def _tle_epoch_to_date(line1: str) -> datetime.datetime | None:
    """
    Parse TLE epoch (YYDDD.FFFFFFFF) into Python datetime.
    """
    try:
        epoch_str = line1[18:32].strip()
        yy = int(epoch_str[:2])
        year = 2000 + yy if yy < 57 else 1900 + yy
        day_frac = float(epoch_str[2:])
        return datetime.datetime(year, 1, 1) + datetime.timedelta(days=day_frac - 1)
    except Exception:
        return None


def parse_tle_with_skyfield(
    name: str,
    line1: str,
    line2: str,
    ts,
) -> dict | None:
    """
    Parse a single TLE with Skyfield/SGP4 and return orbital parameters.
    """
    try:
        sat     = EarthSatellite(line1, line2, name, ts)
        incl    = sat.model.inclo * (180.0 / np.pi)
        ecc     = sat.model.ecco
        n_rev_d = sat.model.no_kozai * (1440.0 / (2.0 * np.pi))
        bstar   = sat.model.bstar

        # Semi-major axis via Kepler's 3rd law
        n_rad_s = sat.model.no_kozai / 60.0
        a_km    = (GM / (n_rad_s ** 2)) ** (1.0 / 3.0)

        perigee_km = a_km * (1.0 - ecc) - EARTH_RADIUS_KM
        apogee_km  = a_km * (1.0 + ecc) - EARTH_RADIUS_KM
        mean_alt   = (perigee_km + apogee_km) / 2.0

        epoch_date = _tle_epoch_to_date(line1)

        return {
            "norad_id":          int(line1[2:7].strip()),
            "name":              name.strip(),
            "epoch_date":        epoch_date,
            "inclination_deg":   round(incl, 4),
            "eccentricity":      round(ecc, 6),
            "mean_motion":       round(n_rev_d, 4),
            "bstar":             bstar,
            "semimajor_km":      round(a_km, 2),
            "perigee_km":        round(perigee_km, 2),
            "apogee_km":         round(apogee_km, 2),
            "mean_altitude_km":  round(mean_alt, 2),
            "is_decayed":        False,
            "actual_days_remaining": np.nan
        }
    except Exception as exc:
        print(f"  Skyfield parse error [{name}]: {exc}")
        return None


def build_orbital_dataframe(
    tles: list[tuple[str, str, str]],
    ts,
) -> pd.DataFrame:
    """
    Parse list of TLE tuples with Skyfield and return a DataFrame.
    """
    print(f"  Parsing {len(tles)} active TLEs with Skyfield/SGP4...")
    records = [parse_tle_with_skyfield(n, l1, l2, ts) for n, l1, l2 in tles]
    records = [r for r in records if r is not None]
    df = pd.DataFrame(records)
    if "epoch_date" in df.columns and not df.empty:
        df = (df.sort_values("epoch_date", ascending=False)
                .drop_duplicates(subset=["norad_id"])
                .reset_index(drop=True))
    print(f"  Parsed {len(df)} unique active satellites.\n")
    return df


# ─── CelesTrak SATCAT & Ground-Truth Training Dataset ─────────────────────────

def download_satcat(
    url: str = SATCAT_URL,
    save_dir: str = "data/raw",
    timeout: int = 60,
) -> pd.DataFrame:
    """
    Download and cache the CelesTrak Satellite Catalog (SATCAT).
    """
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "satcat.csv")

    if os.path.exists(save_path):
        print(f"  Loading cached SATCAT from {save_path} ...")
        df = pd.read_csv(save_path, low_memory=False)
    else:
        print(f"  Downloading SATCAT from {url} ...")
        r = requests.get(url, timeout=timeout)
        r.raise_for_status()
        with open(save_path, "wb") as f:
            f.write(r.content)
        df = pd.read_csv(save_path, low_memory=False)

    df.columns = [c.strip().upper().replace(" ", "_") for c in df.columns]
    return df


def extract_decayed_training_dataset(
    satcat_df: pd.DataFrame,
    max_samples: int = 1500,
) -> pd.DataFrame:
    """
    Extract historical decayed LEO satellites from SATCAT as training data.

    Why this is essential:
    - Active satellites are 'censored' -- their future re-entry date is unknown.
    - Decayed satellites have verified re-entry dates (DECAY_DATE).
    - Lifetime in orbit (DECAY_DATE - LAUNCH_DATE) provides our target variable y.
    - Orbital physics (Perigee, Apogee, Inclination, Period) are fully recorded.

    Target variable y:
        actual_days_remaining = (DECAY_DATE - LAUNCH_DATE).days
    """
    print("  Extracting decayed LEO training examples from SATCAT...")

    decayed = satcat_df[satcat_df["DECAY_DATE"].notna()].copy()

    decayed["PERIGEE"] = pd.to_numeric(decayed["PERIGEE"], errors="coerce")
    decayed["APOGEE"] = pd.to_numeric(decayed["APOGEE"], errors="coerce")
    decayed["PERIOD"] = pd.to_numeric(decayed["PERIOD"], errors="coerce")
    decayed["INCLINATION"] = pd.to_numeric(decayed["INCLINATION"], errors="coerce")
    decayed["NORAD_CAT_ID"] = pd.to_numeric(decayed["NORAD_CAT_ID"], errors="coerce")

    decayed = decayed.dropna(subset=["PERIGEE", "APOGEE", "PERIOD", "INCLINATION", "NORAD_CAT_ID"])
    leo_decayed = decayed[(decayed["PERIGEE"] >= 80) & (decayed["PERIGEE"] <= 2000)].copy()

    leo_decayed["launch_dt"] = pd.to_datetime(leo_decayed["LAUNCH_DATE"], errors="coerce")
    leo_decayed["decay_dt"] = pd.to_datetime(leo_decayed["DECAY_DATE"], errors="coerce")
    leo_decayed["actual_days_remaining"] = (leo_decayed["decay_dt"] - leo_decayed["launch_dt"]).dt.days

    leo_decayed = leo_decayed[
        (leo_decayed["actual_days_remaining"] > 0) &
        (leo_decayed["actual_days_remaining"] <= 18250)
    ].copy()

    r_p = leo_decayed["PERIGEE"] + EARTH_RADIUS_KM
    r_a = leo_decayed["APOGEE"] + EARTH_RADIUS_KM
    a = (r_p + r_a) / 2.0
    ecc = (r_a - r_p) / (r_a + r_p)
    mean_motion = 1440.0 / leo_decayed["PERIOD"]
    mean_alt = (leo_decayed["PERIGEE"] + leo_decayed["APOGEE"]) / 2.0

    df = pd.DataFrame({
        "norad_id":               leo_decayed["NORAD_CAT_ID"].astype(int),
        "name":                   leo_decayed["OBJECT_NAME"].fillna("UNKNOWN").astype(str),
        "epoch_date":             leo_decayed["launch_dt"],
        "inclination_deg":        leo_decayed["INCLINATION"].round(4),
        "eccentricity":           ecc.round(6),
        "mean_motion":            mean_motion.round(4),
        "bstar":                  np.nan,
        "semimajor_km":           a.round(2),
        "perigee_km":             leo_decayed["PERIGEE"].round(2),
        "apogee_km":              leo_decayed["APOGEE"].round(2),
        "mean_altitude_km":       mean_alt.round(2),
        "is_decayed":             True,
        "actual_days_remaining":  leo_decayed["actual_days_remaining"].astype(float)
    })

    if len(df) > max_samples:
        df = df.sample(n=max_samples, random_state=42).reset_index(drop=True)

    print(f"  Extracted {len(df)} historical decayed LEO objects for training.")
    return df


# ─── UCS Satellite Database ───────────────────────────────────────────────────

UCS_COLUMNS = {
    "NORAD Number":                       "norad_id",
    "Name of Satellite, Alternate Names": "ucs_name",
    "Country of Operator/Owner":          "country",
    "Users":                              "users",
    "Purpose":                            "purpose",
    "Class of Orbit":                     "orbit_class",
    "Type of Orbit":                      "orbit_type",
    "Perigee (km)":                       "ucs_perigee_km",
    "Apogee (km)":                        "ucs_apogee_km",
    "Inclination (degrees)":              "ucs_inclination_deg",
    "Launch Mass (kg.)":                  "launch_mass_kg",
    "Dry Mass (kg.)":                     "dry_mass_kg",
    "Power (watts)":                      "power_watts",
    "Date of Launch":                     "launch_date",
    "Expected Lifetime (yrs.)":           "expected_lifetime_yrs",
}

def download_ucs_database(
    xlsx_url: str = UCS_XLSX_URL,
    txt_fallback: str = UCS_TXT_URL,
    save_dir: str = "data/raw",
    timeout: int = 45,
) -> pd.DataFrame:
    """
    Download UCS Satellite Database, filter LEO entries.
    """
    os.makedirs(save_dir, exist_ok=True)
    df = None
    xlsx_path = os.path.join(save_dir, "ucs_satellite_database.xlsx")
    txt_path  = os.path.join(save_dir, "ucs_satellite_database.txt")

    if os.path.exists(xlsx_path):
        try:
            print(f"  Loading cached UCS Excel: {xlsx_path}")
            df = pd.read_excel(xlsx_path, sheet_name=0)
        except Exception:
            pass

    if df is None:
        try:
            print("  Downloading UCS Excel from official link...")
            headers = {"User-Agent": "Mozilla/5.0"}
            r = requests.get(xlsx_url, headers=headers, timeout=timeout)
            r.raise_for_status()
            with open(xlsx_path, "wb") as f:
                f.write(r.content)
            df = pd.read_excel(xlsx_path, sheet_name=0)
            print(f"  UCS Excel loaded: {len(df)} rows.")
        except Exception as e:
            print(f"  UCS Excel download failed ({e}), trying tab-delimited text fallback...")
            try:
                headers = {"User-Agent": "Mozilla/5.0"}
                r = requests.get(txt_fallback, headers=headers, timeout=timeout)
                r.raise_for_status()
                with open(txt_path, "wb") as f:
                    f.write(r.content)
                df = pd.read_csv(txt_path, sep="\t", encoding="latin-1", low_memory=False)
                print(f"  UCS Text loaded: {len(df)} rows.")
            except Exception as e2:
                print(f"  UCS download unavailable ({e2}). Proceeding with default metadata.")
                return pd.DataFrame(columns=["norad_id", "dry_mass_kg", "launch_mass_kg", "expected_lifetime_yrs"])

    return _clean_ucs(df)


def _clean_ucs(df: pd.DataFrame) -> pd.DataFrame:
    # Strip whitespace from column names
    df.columns = [str(c).strip() for c in df.columns]

    available = {k: v for k, v in UCS_COLUMNS.items() if k in df.columns}
    df = df[list(available.keys())].rename(columns=available).copy()

    if "norad_id" in df.columns:
        df["norad_id"] = pd.to_numeric(df["norad_id"], errors="coerce")
        df = df.dropna(subset=["norad_id"])
        df["norad_id"] = df["norad_id"].astype(int)

    # Clean numeric fields with comma separators
    for col in ["ucs_perigee_km", "ucs_apogee_km", "launch_mass_kg",
                "dry_mass_kg", "power_watts", "expected_lifetime_yrs"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.replace(",", "").str.strip()
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "ucs_perigee_km" in df.columns:
        df = df[df["ucs_perigee_km"] < 2000].copy()

    df = df.drop_duplicates(subset=["norad_id"]).reset_index(drop=True)
    print(f"  UCS cleaned: {len(df)} LEO records.\n")
    return df


# ─── Data Consolidation ───────────────────────────────────────────────────────

def merge_all(
    active_orbital_df: pd.DataFrame,
    decayed_df: pd.DataFrame,
    ucs_df: pd.DataFrame,
    save_path: str = "data/processed/merged_satellite_data.csv",
) -> pd.DataFrame:
    """
    Concatenate active and decayed satellite records, then left join UCS physical metadata.
    """
    print("  Combining active and historical decayed datasets...")
    combined = pd.concat([active_orbital_df, decayed_df], ignore_index=True)
    combined = combined.drop_duplicates(subset=["norad_id"], keep="first")

    print("  Merging UCS physical metadata on NORAD ID...")
    df = pd.merge(combined, ucs_df, on="norad_id", how="left")

    total = len(df)
    decayed_count = df["is_decayed"].sum()
    has_launch_mass = df["launch_mass_kg"].notna().sum() if "launch_mass_kg" in df.columns else 0
    has_dry_mass = df["dry_mass_kg"].notna().sum() if "dry_mass_kg" in df.columns else 0

    print(f"  Final consolidated dataset: {total} satellites across {df.shape[1]} features.")
    print(f"    - Historical Decayed (supervised training targets): {decayed_count}")
    print(f"    - Active Satellites (inference / prediction targets): {total - decayed_count}")
    print(f"    - Linked Launch Mass from UCS:                       {has_launch_mass}")
    print(f"    - Linked Dry Mass from UCS:                          {has_dry_mass}")

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    df.to_csv(save_path, index=False)
    print(f"  Saved -> {save_path}\n")
    return df


# ─── End-to-End Phase 1 Pipeline ──────────────────────────────────────────────

def run_phase1_pipeline(
    max_active: int = 300,
    max_decayed: int = 1000,
    raw_dir: str = "data/raw",
    save_path: str = "data/processed/merged_satellite_data.csv",
) -> pd.DataFrame:
    """
    Full Phase 1 execution:
      1. Fetch and parse active LEO TLEs with Skyfield.
      2. Download SATCAT and extract decayed satellite training targets.
      3. Download UCS satellite metadata.
      4. Merge into unified training and evaluation dataset.
    """
    print("=" * 65)
    print("PHASE 1 -- SATELLITE DATA ACQUISITION & INTEGRATION PIPELINE")
    print("=" * 65)

    ts = load.timescale(builtin=True)

    # 1. Active satellites from CelesTrak groups
    print("\n[Step 1] Fetching active LEO TLEs from CelesTrak...")
    active_tles = fetch_all_celestrak_groups(max_satellites=max_active, raw_dir=raw_dir)
    active_df = build_orbital_dataframe(active_tles, ts)

    # 2. Historical decayed satellites from SATCAT
    print("[Step 2] Processing CelesTrak SATCAT for historical decayed satellites...")
    satcat_df = download_satcat(save_dir=raw_dir)
    decayed_df = extract_decayed_training_dataset(satcat_df, max_samples=max_decayed)

    # 3. UCS physical metadata
    print("[Step 3] Fetching UCS Satellite Database...")
    ucs_df = download_ucs_database(save_dir=raw_dir)

    # 4. Final Merge
    print("[Step 4] Merging datasets...")
    merged_df = merge_all(active_df, decayed_df, ucs_df, save_path=save_path)

    print("=" * 65)
    print("Phase 1 Pipeline Successfully Finished!")
    print(f"Final output: {save_path}")
    print("=" * 65)
    return merged_df


if __name__ == "__main__":
    df = run_phase1_pipeline()
