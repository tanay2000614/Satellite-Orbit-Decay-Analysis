# Satellite Orbit Decay Analysis

A university project that analyzes satellite orbital decay using physics baselines and machine‑learning models (Random Forest, XGBoost, Linear Regression).

## Results (excerpt)

| Model            | MAE (days) | R²   |
|------------------|------------|------|
| Physics baseline | 3426.7     | -1.1246 |
| Linear Regression| 3149.1     | 0.0745 |
| Random Forest    | **1804.8** | 0.5133 |
| XGBoost          | 1976.9     | 0.4855 |

**Top feature:** `inclination_deg` (≈68 % importance)

## Project Structure

```
Satellite‑Orbit‑Decay‑Analysis/
├─ data/
│  ├─ raw/               # raw datasets
│  └─ processed/         # processed CSVs
├─ models/               # trained .pkl files (large, consider Git LFS)
├─ notebooks/            # Jupyter notebooks
├─ content/              # reports, presentations, cheat sheets
├─ reports/figures/      # PNG charts
├─ generate_academic_deliverables.py
├─ run_phase3.py
├─ requirements.txt
└─ README.md
```

## How to Run

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the Phase‑3 pipeline:
   ```bash
   python run_phase3.py
   ```
3. Open the Jupyter notebook for exploration:
   ```bash
   jupyter notebook notebooks/master_satellite_orbit_decay.ipynb
   ```

## Technologies
- Python 3.10
- pandas, numpy, scikit‑learn, xgboost, matplotlib, seaborn
- Jupyter Notebook
- Git for version control

## License
MIT License (feel free to adapt for academic use).
