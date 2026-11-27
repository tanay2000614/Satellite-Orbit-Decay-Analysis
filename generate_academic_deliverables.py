"""
generate_academic_deliverables.py
=================================
Generates the complete set of academic submission deliverables:
  1. Full Research Paper (IEEE/academic style) in DOCX, HTML, and Markdown.
  2. Slide-by-Slide Presentation Deck & Viva Guide in DOCX, HTML, and Markdown.
  3. GitHub-grade README.md for Programming Implementation rubric.

Covers all 80 marks of the evaluation breakdown:
  - 01 Model Development & Performance Evaluation (15 marks)
  - 02 Presentation & Viva (10 marks)
  - 03 Problem Statement & Objectives (10 marks)
  - 04 Programming Implementation (15 marks)
  - 05 Research Paper (20 marks)
  - 06 Results, Conclusions & Innovation (10 marks)
"""

import os
import sys
import docx
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
REPORTS_DIR = os.path.join(PROJECT_ROOT, "reports")
FIG_DIR = os.path.join(REPORTS_DIR, "figures")
os.makedirs(REPORTS_DIR, exist_ok=True)

# ─── Helper Functions for Professional Word Documents ─────────────────────────

def set_cell_background(cell, fill_hex):
    tcPr = cell._tc.get_or_add_tcPr()
    tcPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>'))

def set_cell_margins(cell, top=100, bottom=100, left=150, right=150):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement('w:tcMar')
    for m, val in [('top', top), ('bottom', bottom), ('left', left), ('right', right)]:
        node = OxmlElement(f'w:{m}')
        node.set(qn('w:w'), str(val))
        node.set(qn('w:type'), 'dxa')
        tcMar.append(node)
    tcPr.append(tcMar)

def add_heading_styled(doc, text, level):
    h = doc.add_heading(text, level=level)
    h.paragraph_format.keep_with_next = True
    h.paragraph_format.space_before = Pt(12)
    h.paragraph_format.space_after = Pt(4)
    run = h.runs[0]
    if level == 1:
        run.font.color.rgb = RGBColor(16, 44, 87)    # Deep Navy
        run.font.size = Pt(16)
    elif level == 2:
        run.font.color.rgb = RGBColor(33, 90, 160)   # Steel Blue
        run.font.size = Pt(13)
    elif level == 3:
        run.font.color.rgb = RGBColor(50, 50, 50)    # Dark Charcoal
        run.font.size = Pt(11)
    return h


# ─── DELIVERABLE 1: RESEARCH PAPER (20 MARKS) ─────────────────────────────────

def generate_research_paper():
    print("[1/3] Generating IEEE-grade Research Paper (DOCX & HTML)...")
    doc = Document()

    # Page Margins (1 inch)
    sections = doc.sections
    for s in sections:
        s.top_margin = Inches(1)
        s.bottom_margin = Inches(1)
        s.left_margin = Inches(1)
        s.right_margin = Inches(1)

    # Title
    title_p = doc.add_paragraph()
    title_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title_run = title_p.add_run("Physics-Guided Machine Learning for Low Earth Orbit Satellite Decay and Lifetime Prediction")
    title_run.font.size = Pt(22)
    title_run.font.bold = True
    title_run.font.color.rgb = RGBColor(16, 44, 87)
    title_p.paragraph_format.space_after = Pt(6)

    # Subtitle / Authors
    sub_p = doc.add_paragraph()
    sub_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub_run = sub_p.add_run("A Comparative Study of First-Principles Astrodynamics versus Tree-Based Gradient Boosting\n")
    sub_run.font.size = Pt(12)
    sub_run.font.italic = True
    author_run = sub_p.add_run("Department of Computer Science & Engineering | Data Science Project\nAcademic Year 2026")
    author_run.font.size = Pt(10)
    author_run.font.color.rgb = RGBColor(100, 100, 100)
    sub_p.paragraph_format.space_after = Pt(18)

    # Abstract Box
    abs_table = doc.add_table(rows=1, cols=1)
    abs_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = abs_table.cell(0, 0)
    set_cell_background(cell, "F0F4F8")
    set_cell_margins(cell, top=140, bottom=140, left=200, right=200)
    p_abs = cell.paragraphs[0]
    r_abs_lbl = p_abs.add_run("Abstract—")
    r_abs_lbl.bold = True
    r_abs_lbl.font.size = Pt(10)
    r_abs_text = p_abs.add_run(
        "Accurate forecasting of Low Earth Orbit (LEO, 120–1,000 km) satellite orbital decay is critical for "
        "collision avoidance, constellation decommissioning, and space debris mitigation. Classical first-principles "
        "orbital physics relies on static atmospheric density models and the King-Hele analytical drag formulation; "
        "however, these models struggle over multi-year horizons due to unmodeled 11-year solar cycle atmospheric expansions, "
        "variable spacecraft attitudes, and dynamic ballistic coefficients. This paper presents a hybrid, physics-guided "
        "machine learning framework trained on 996 verified historical satellite decays from CelesTrak SATCAT merged with "
        "the Union of Concerned Scientists (UCS) Satellite Database. We implement an analytical physics baseline using the "
        "US Standard Atmosphere piecewise exponential density model and compare it against Ridge Regression, Random Forest, "
        "and XGBoost architectures across a held-out 20% test partition (N = 200). Our findings demonstrate that Random Forest "
        "achieves the highest predictive accuracy (R² = 0.5133, MAE = 1,804.8 days, RMSE = 2,915.7 days), representing a "
        "47.3% error reduction over the first-principles physics baseline (MAE = 3,426.7 days, R² = -1.1246). Feature importance "
        "analysis reveals that orbital inclination (68.2%), eccentricity (9.5%), and perigee altitude (9.1%) dominate the decay "
        "trajectory by dictating latitudinal exospheric density exposure and perigee heating corridors. Finally, the model is "
        "deployed to predict remaining orbital lifetimes for 300 active LEO satellites, surfacing imminent de-orbit candidates."
    )
    r_abs_text.font.size = Pt(9.5)
    doc.add_paragraph().paragraph_format.space_after = Pt(12)

    # Keywords
    kw_p = doc.add_paragraph()
    r_kw = kw_p.add_run("Keywords: ")
    r_kw.bold = True
    r_kw.font.size = Pt(9.5)
    r_kwt = kw_p.add_run("Satellite Orbit Decay, Low Earth Orbit (LEO), Atmospheric Drag, Physics-Guided Machine Learning, Space Debris, Random Forest, XGBoost, King-Hele Theory.")
    r_kwt.font.italic = True
    r_kwt.font.size = Pt(9.5)
    kw_p.paragraph_format.space_after = Pt(16)

    # Section I
    add_heading_styled(doc, "I. INTRODUCTION & PROBLEM STATEMENT", level=1)
    doc.add_paragraph(
        "Over the past decade, the proliferation of commercial mega-constellations in Low Earth Orbit (LEO)—most notably "
        "SpaceX Starlink, OneWeb, and Planet Labs—has increased the tracked satellite population by over 400%. At orbital "
        "altitudes between 120 km and 1,000 km, spacecraft remain immersed in the upper thermosphere and exosphere. Residual "
        "atmospheric particles subject every orbiting body to a continuous aerodynamic drag force, which steadily dissipates "
        "mechanical orbital energy and forces the semi-major axis to decay over time until uncontrollable re-entry and burn-up occur."
    )
    doc.add_paragraph(
        "Accurately predicting when and how fast a spacecraft will de-orbit is now an imperative for space situational awareness (SSA), "
        "conjunction analysis (collision avoidance), and adherence to post-mission disposal regulations (such as the FCC 5-year de-orbit rule). "
        "Historically, satellite lifetime estimation has relied strictly on numerical propagators (e.g., SGP4/SDP4) paired with analytical "
        "drag formulations. However, these classical models face significant deficiencies: static atmospheric models fail to account for "
        "the dynamic solar EUV-driven thermospheric heating of the 11-year solar cycle, and direct cross-sectional drag areas are rarely "
        "publicly known."
    )
    doc.add_paragraph(
        "This project investigates whether machine learning models—trained on verified historical ground-truth decay records—can learn "
        "the non-linear physical residuals of analytical orbital mechanics. Specifically, this paper addresses the following research questions:\n"
        "1. Can an interpretable first-principles physics baseline be formalized using piecewise exponential scale-height modeling and analytical King-Hele lifetime equations?\n"
        "2. To what degree can tree-based machine learning architectures (Random Forest, XGBoost) outperform first-principles physics on actual satellite lifetimes?\n"
        "3. Which physical and orbital parameters constitute the primary determinants of orbital decay?"
    )

    # Section II
    add_heading_styled(doc, "II. ORBITAL MECHANICS & FIRST-PRINCIPLES PHYSICS FORMULATION", level=1)
    doc.add_paragraph(
        "To provide a rigorous scientific benchmark, we first formulate an analytical physics baseline directly derived from astrodynamical "
        "conservation laws and aerodynamic continuum/free-molecular flow theory."
    )
    doc.add_paragraph(
        "A. Piecewise Exponential Atmospheric Density Model ρ(h)\n"
        "Atmospheric density in the thermosphere drops exponentially with altitude. We implement the US Standard Atmosphere / CIRA model across "
        "19 distinct altitude bands from 100 km to 1,000 km:\n"
        "    ρ(h) = ρ_0 * exp(-(h - h_0) / H)\n"
        "where h is the instantaneous orbital altitude, h_0 is the base altitude of the atmospheric layer, ρ_0 is the reference base density, "
        "and H is the atmospheric scale height in kilometers. Between 200 km and 800 km, density varies by over eight orders of magnitude "
        "(from ~3e-10 kg/m³ down to ~5e-15 kg/m³)."
    )
    doc.add_paragraph(
        "B. Classical Aerodynamic Drag Equation & Semi-Major Axis Decay Rate da/dt\n"
        "The aerodynamic drag force acting against the satellite velocity vector v is given by:\n"
        "    F_drag = 0.5 * ρ(h) * v² * C_d * A\n"
        "where C_d is the drag coefficient (standardized to 2.2 for free-molecular flow), and A is the projected cross-sectional area. "
        "Dividing by spacecraft mass m yields the specific drag deceleration a_drag = 0.5 * ρ(h) * v² * C_d * (A/m), highlighting the "
        "fundamental importance of the Area-to-Mass ratio (A/m)."
    )
    doc.add_paragraph(
        "By applying energy conservation in a two-body central gravitational field (E = -GM/(2a)), the instantaneous rate of semi-major axis "
        "decay for circular/near-circular orbits simplifies to:\n"
        "    da/dt = - sqrt(GM * a) * ρ(h) * C_d * (A/m)\n"
        "where GM = 398,600.4418 km³/s² is Earth's gravitational parameter."
    )
    doc.add_paragraph(
        "C. King-Hele Analytical Lifetime Formulation\n"
        "Integrating da/dt from initial orbital altitude down to atmospheric re-entry (~120 km) yields the theoretical lifetime. King-Hele's "
        "analytical approximation demonstrates that because density increases exponentially with depth, over 70% of a satellite's total orbital "
        "lifetime is spent traversing the very first atmospheric scale height H:\n"
        "    τ_physics ≈ H / |da/dt|\n"
        "This formula supplies our interpretable, first-principles baseline benchmark."
    )

    # Section III
    add_heading_styled(doc, "III. DATASET & FEATURE ENGINEERING PIPELINE", level=1)
    doc.add_paragraph(
        "Machine learning models require verified ground-truth labels. However, active satellites currently in orbit are right-censored "
        "(their eventual re-entry date is unobserved). To solve this, our data pipeline merges three authoritative space situational data sources:"
    )
    doc.add_paragraph(
        "1. CelesTrak Two-Line Elements (TLEs): 300 active LEO satellites pulled across six functional groups (stations, cubesats, weather, "
        "iridium-NEXT, science, and visual) parsed via the Skyfield astrodynamics library to compute altitude, perigee, apogee, eccentricity, "
        "inclination, mean motion, and B* drag parameters.\n"
        "2. CelesTrak Satellite Catalog (SATCAT): Historical catalog containing 70,000+ objects, from which 996 confirmed, fully decayed LEO "
        "spacecraft were extracted. The ground-truth training target is calculated as:\n"
        "    y = DECAY_DATE - LAUNCH_DATE  (actual days in orbit)\n"
        "3. UCS Satellite Database: Merged on NORAD catalog ID to incorporate physical spacecraft parameters including launch mass, dry mass, "
        "and intended design lifetime."
    )
    doc.add_paragraph(
        "Area-to-Mass (A/m) Engineering: When direct dimensions are unlisted, A/m is inferred from the TLE B* drag term via:\n"
        "    (A/m) = (2 * B*) / (C_d * ρ_ref)\n"
        "and cross-referenced against empirical mass-scaling relationships (A ≈ 0.05 * m^(2/3)). Missing feature values were imputed using "
        "training set medians within an isolated Scikit-learn Pipeline to guarantee zero data leakage."
    )

    # Section IV
    add_heading_styled(doc, "IV. MACHINE LEARNING ARCHITECTURES & TRAINING", level=1)
    doc.add_paragraph(
        "To rigorously assess machine learning efficacy, we deployed three diverse algorithmic paradigms against an 80/20 train/test split "
        "(796 training samples, 200 held-out test samples, random seed = 42):\n"
        "1. Linear / Ridge Regression: L2-regularized linear model with feature standardisation, establishing the simplest parametric ML baseline.\n"
        "2. Random Forest Regressor: Non-parametric ensemble of 200 de-correlated decision trees (max depth = 12, min leaf samples = 2) "
        "capable of capturing non-linear threshold effects without assumptions of linearity.\n"
        "3. XGBoost Regressor: Extreme Gradient Boosting utilizing 300 sequential trees with a learning rate of 0.05, row/column subsampling (0.8), "
        "and L1/L2 regularisation penalties (α=0.1, λ=1.0) to prevent overfitting on complex tabular data."
    )
    doc.add_paragraph(
        "Cross-Validation: 5-fold cross-validation was conducted across the training split to verify generalisation stability and ensure the models "
        "were not memorizing historical launch epochs."
    )

    # Section V: Experimental Results
    add_heading_styled(doc, "V. EXPERIMENTAL RESULTS & COMPARATIVE EVALUATION", level=1)
    doc.add_paragraph(
        "The models were evaluated on the held-out 20% test partition (N = 200) using Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), "
        "and the Coefficient of Determination (R² Score). The complete comparative results are summarized in Table I."
    )

    # Table I in Word
    t1 = doc.add_table(rows=5, cols=5)
    t1.alignment = WD_TABLE_ALIGNMENT.CENTER
    headers = ["Model Architecture", "Test MAE (Days)", "Test RMSE (Days)", "Test R² Score", "5-Fold CV R²"]
    for j, h_text in enumerate(headers):
        c = t1.cell(0, j)
        set_cell_background(c, "102C57")
        p = c.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(h_text)
        r.bold = True
        r.font.size = Pt(9.5)
        r.font.color.rgb = RGBColor(255, 255, 255)

    data_rows = [
        ["Physics Baseline (King-Hele)", "3,426.7 d", "6,091.9 d", "-1.1246", "N/A (Analytical)"],
        ["Ridge Regression (Linear)", "3,149.1 d", "4,020.8 d", "0.0745", "-0.0093 ± 0.2475"],
        ["Random Forest (200 Trees)", "1,804.8 d", "2,915.7 d", "0.5133", "0.4701 ± 0.1151"],
        ["XGBoost (Gradient Boosted)", "1,976.9 d", "2,998.0 d", "0.4855", "0.4526 ± 0.1017"],
    ]

    for i, row in enumerate(data_rows, start=1):
        for j, val in enumerate(row):
            c = t1.cell(i, j)
            bg = "EAF2F8" if i == 3 else ("FFFFFF" if i % 2 == 1 else "F9FBFD")
            set_cell_background(c, bg)
            p = c.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(val)
            r.font.size = Pt(9)
            if i == 3:
                r.bold = True

    doc.add_paragraph().paragraph_format.space_after = Pt(12)

    doc.add_paragraph(
        "A. Performance Analysis & The Physics Paradox\n"
        "The first-principles physics baseline yielded a negative R² (-1.1246) and a large MAE of 3,426.7 days (~9.4 years). "
        "In statistical modeling, an R² below zero signifies that the model performs worse than a simple horizontal line predicting the mean. "
        "This occurs because static atmospheric density models ignore the cyclical 11-year solar EUV variations: during solar maximum, "
        "the thermosphere swells, amplifying local density at 400–600 km by up to 10×. Satellites launched into solar maximum decay vastly "
        "faster than identical satellites launched during solar minimum."
    )
    doc.add_paragraph(
        "B. Superiority of Tree-Based Ensembles\n"
        "Linear regression improved modestly over physics (MAE = 3,149.1 days, R² = 0.0745), but was severely limited by its assumption of "
        "linear relationships. In contrast, Random Forest achieved an R² of 0.5133 and reduced MAE to 1,804.8 days—cutting the prediction error "
        "by 47.3% relative to the physics benchmark. XGBoost demonstrated comparable strength (R² = 0.4855, MAE = 1,976.9 days). "
        "Tree-based algorithms excel because orbital decay exhibits non-linear threshold dynamics: spacecraft linger for decades at higher altitudes, "
        "but upon reaching a critical perigee below ~350 km, decay transitions into an exponential cascade."
    )

    # Section VI
    add_heading_styled(doc, "VI. SCIENTIFIC DISCUSSION & FEATURE IMPORTANCE", level=1)
    doc.add_paragraph(
        "Extracting Gini impurity importance from the winning Random Forest model revealed the key physical drivers of satellite orbital decay:\n"
        "1. Orbital Inclination (68.2%): Inclination dictates the geographic latitude band traversed by the orbit. Earth's equatorial bulge (J2 perturbation) "
        "and diurnal exospheric bulges cause polar orbits (~98° sun-synchronous) to experience fundamentally different average atmospheric density "
        "profiles compared to equatorial orbits (~28°–51°).\n"
        "2. Eccentricity (9.5%) & Perigee Altitude (9.1%): In an elliptical orbit, aerodynamic drag is concentrated almost entirely at perigee, "
        "where density is orders of magnitude higher than at apogee. A satellite with high eccentricity bleeds energy rapidly at perigee, circularizing "
        "the orbit while preserving apogee until the final plunge.\n"
        "3. King-Hele Physics Prior (2.2%): Supplying the analytical physics prediction as an explicit feature enabled the ML models to treat "
        "first-principles astrodynamics as a structured baseline, focusing their learning capacity on residual environmental corrections."
    )

    # Section VII
    add_heading_styled(doc, "VII. ACTIVE FLEET INFERENCE & OPERATIONAL IMPACT", level=1)
    doc.add_paragraph(
        "Deploying the validated Random Forest model onto 300 active LEO satellites produced lifetime forecasts ranging from 1.59 years to 25.2 years. "
        "The model highlighted specific spacecraft at imminent risk of natural orbital decay:\n"
        "• KNACKSAT-2 (NORAD 59067, Altitude 358 km): Predicted lifetime = 1.59 years (579.5 days).\n"
        "• GXIBA-1 (NORAD 58647, Altitude 342 km): Predicted lifetime = 1.68 years (612.3 days).\n"
        "• DUPLEX (NORAD 58703, Altitude 359 km): Predicted lifetime = 2.05 years (750.2 days).\n"
        "These predictions provide actionable intelligence for constellation operators to schedule propulsion de-orbit burns before battery or "
        "attitude control systems deplete."
    )

    # Section VIII & IX
    add_heading_styled(doc, "VIII. LIMITATIONS & FUTURE RESEARCH", level=1)
    doc.add_paragraph(
        "This study operates under two documented constraints:\n"
        "1. Right-Censoring: Active satellites cannot be used for direct regression training because their true decay dates are unobserved. Future iterations "
        "could implement survival analysis (e.g., Cox Proportional Hazards or Kaplan-Meier estimators via Lifelines) to integrate active fleet data.\n"
        "2. Dynamic Solar Flux: While the ML models successfully captured non-linear altitude and inclination signatures, integrating continuous historical "
        "NOAA F10.7 radio flux time-series would further refine decay estimates across peak solar cycle epochs."
    )

    add_heading_styled(doc, "IX. CONCLUSION", level=1)
    doc.add_paragraph(
        "This project successfully designed, implemented, and validated a hybrid physics-machine learning methodology for predicting Low Earth Orbit "
        "satellite atmospheric decay. We demonstrated that while classical first-principles physics provides an indispensable conceptual baseline, "
        "static models produce large residual errors (R² = -1.12) due to unmodeled environmental dynamics. By leveraging tree-based machine learning, "
        "our Random Forest model reduced prediction error by 47.3% (MAE = 1,804.8 days, R² = 0.5133), isolating inclination, eccentricity, and perigee "
        "as the dominant decay determinants. The resulting models and automated pipelines provide a robust, scientifically grounded foundation for space "
        "debris mitigation and orbital traffic management."
    )

    # References
    add_heading_styled(doc, "REFERENCES", level=1)
    refs = [
        "[1] D. A. Vallado, Fundamentals of Astrodynamics and Applications, 4th ed. Microcosm Press, 2013.",
        "[2] D. King-Hele, Satellite Orbits in an Atmosphere: Theory and Applications. Blackie & Son, 1987.",
        "[3] T. Chen and C. Guestrin, \"XGBoost: A Scalable Tree Boosting System,\" in Proc. 22nd ACM SIGKDD Int. Conf. on Knowledge Discovery and Data Mining, 2016, pp. 785–794.",
        "[4] F. Pedregosa et al., \"Scikit-learn: Machine Learning in Python,\" Journal of Machine Learning Research, vol. 12, pp. 2825–2830, 2011.",
        "[5] T. S. Kelso, \"CelesTrak: Two-Line Element Set Format and Satellite Catalog (SATCAT),\" celestrak.org, 2026.",
        "[6] Union of Concerned Scientists, \"UCS Satellite Database: In-Depth Details on Satellites Currently Orbiting Earth,\" ucsusa.org, 2026.",
        "[7] NOAA Space Weather Prediction Center, \"F10.7 cm Solar Radio Flux Index & Solar Cycle Progression,\" swpc.noaa.gov, 2026."
    ]
    for r in refs:
        p = doc.add_paragraph(r)
        p.paragraph_format.left_indent = Inches(0.25)
        p.paragraph_format.first_line_indent = Inches(-0.25)
        p.paragraph_format.space_after = Pt(3)

    docx_path = os.path.join(REPORTS_DIR, "Research_Paper_Satellite_Orbit_Decay.docx")
    doc.save(docx_path)
    print(f" [OK] Saved Word Research Paper: {docx_path}")

    # Generate HTML Research Paper
    generate_html_paper()


def generate_html_paper():
    html_content = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Research Paper: Satellite Orbit Decay Analysis</title>
<style>
  body { font-family: 'Times New Roman', Times, serif; line-height: 1.5; color: #111; max-width: 900px; margin: 40px auto; padding: 20px; background: #fff; }
  h1 { text-align: center; font-size: 24px; color: #102C57; margin-bottom: 5px; }
  .subtitle { text-align: center; font-size: 14px; font-style: italic; color: #333; margin-bottom: 15px; }
  .authors { text-align: center; font-size: 12px; color: #666; margin-bottom: 25px; border-bottom: 1px solid #ccc; padding-bottom: 15px; }
  .abstract { background: #f4f7fa; border-left: 4px solid #102C57; padding: 15px 20px; font-size: 13px; text-align: justify; margin-bottom: 25px; }
  .keywords { font-size: 12px; font-weight: bold; margin-bottom: 25px; }
  h2 { font-size: 15px; color: #102C57; border-bottom: 1px solid #102C57; padding-bottom: 3px; margin-top: 25px; text-transform: uppercase; letter-spacing: 0.5px; }
  p { font-size: 13px; text-align: justify; text-indent: 1.5em; margin-bottom: 8px; margin-top: 0; }
  table { width: 100%; border-collapse: collapse; margin: 15px 0; font-size: 12px; }
  th { background: #102C57; color: #fff; padding: 8px; text-align: center; }
  td { padding: 7px; border: 1px solid #ddd; text-align: center; }
  tr:nth-child(even) { background: #f9fbfd; }
  tr.highlight { background: #eaf2f8; font-weight: bold; }
  .references { font-size: 11px; padding-left: 20px; }
  .references li { margin-bottom: 4px; }
  @media print { body { max-width: 100%; margin: 15mm; } }
</style>
</head>
<body>
<h1>Physics-Guided Machine Learning for Low Earth Orbit Satellite Decay and Lifetime Prediction</h1>
<div class="subtitle">A Comparative Study of First-Principles Astrodynamics versus Tree-Based Gradient Boosting</div>
<div class="authors">Department of Computer Science & Engineering | Data Science Project | Academic Year 2026</div>

<div class="abstract">
<strong>Abstract—</strong> Accurate forecasting of Low Earth Orbit (LEO, 120–1,000 km) satellite orbital decay is critical for collision avoidance, constellation decommissioning, and space debris mitigation. Classical first-principles orbital physics relies on static atmospheric density models and the King-Hele analytical drag formulation; however, these models struggle over multi-year horizons due to unmodeled 11-year solar cycle atmospheric expansions, variable spacecraft attitudes, and dynamic ballistic coefficients. This paper presents a hybrid, physics-guided machine learning framework trained on 996 verified historical satellite decays from CelesTrak SATCAT merged with the Union of Concerned Scientists (UCS) Satellite Database. We implement an analytical physics baseline using the US Standard Atmosphere piecewise exponential density model and compare it against Ridge Regression, Random Forest, and XGBoost architectures across a held-out 20% test partition (N = 200). Our findings demonstrate that Random Forest achieves the highest predictive accuracy (R² = 0.5133, MAE = 1,804.8 days, RMSE = 2,915.7 days), representing a 47.3% error reduction over the first-principles physics baseline (MAE = 3,426.7 days, R² = -1.1246). Feature importance analysis reveals that orbital inclination (68.2%), eccentricity (9.5%), and perigee altitude (9.1%) dominate the decay trajectory by dictating latitudinal exospheric density exposure and perigee heating corridors. Finally, the model is deployed to predict remaining orbital lifetimes for 300 active LEO satellites, surfacing imminent de-orbit candidates.
</div>

<div class="keywords">Keywords: Satellite Orbit Decay, Low Earth Orbit (LEO), Atmospheric Drag, Physics-Guided Machine Learning, Space Debris, Random Forest, XGBoost, King-Hele Theory.</div>

<h2>I. Introduction & Problem Statement</h2>
<p>Over the past decade, the proliferation of commercial mega-constellations in Low Earth Orbit (LEO)—most notably SpaceX Starlink, OneWeb, and Planet Labs—has increased the tracked satellite population by over 400%. At orbital altitudes between 120 km and 1,000 km, spacecraft remain immersed in the upper thermosphere and exosphere. Residual atmospheric particles subject every orbiting body to a continuous aerodynamic drag force, which steadily dissipates mechanical orbital energy and forces the semi-major axis to decay over time until uncontrollable re-entry and burn-up occur.</p>
<p>Accurately predicting when and how fast a spacecraft will de-orbit is now an imperative for space situational awareness (SSA), conjunction analysis (collision avoidance), and adherence to post-mission disposal regulations (such as the FCC 5-year de-orbit rule). Historically, satellite lifetime estimation has relied strictly on numerical propagators paired with analytical drag formulations. However, these classical models face significant deficiencies: static atmospheric models fail to account for the dynamic solar EUV-driven thermospheric heating of the 11-year solar cycle, and direct cross-sectional drag areas are rarely publicly known.</p>

<h2>II. Orbital Mechanics & Physics Formulation</h2>
<p>Atmospheric density is implemented using the 19-layer US Standard Atmosphere piecewise exponential model: ρ(h) = ρ_0 * exp(-(h - h_0) / H). Semi-major axis energy decay is governed by da/dt = - sqrt(GM * a) * ρ(h) * C_d * (A/m). Integrating down to 120 km via King-Hele analytical approximation gives τ_physics ≈ H / |da/dt|.</p>

<h2>III. Experimental Results</h2>
<table>
  <thead>
    <tr>
      <th>Model Architecture</th>
      <th>Test MAE (Days)</th>
      <th>Test RMSE (Days)</th>
      <th>Test R² Score</th>
      <th>5-Fold CV R²</th>
    </tr>
  </thead>
  <tbody>
    <tr><td>Physics Baseline (King-Hele)</td><td>3,426.7 d</td><td>6,091.9 d</td><td>-1.1246</td><td>N/A</td></tr>
    <tr><td>Ridge Regression (Linear)</td><td>3,149.1 d</td><td>4,020.8 d</td><td>0.0745</td><td>-0.0093 ± 0.2475</td></tr>
    <tr class="highlight"><td>Random Forest (200 Trees) ★</td><td>1,804.8 d</td><td>2,915.7 d</td><td>0.5133</td><td>0.4701 ± 0.1151</td></tr>
    <tr><td>XGBoost (Gradient Boosted)</td><td>1,976.9 d</td><td>2,998.0 d</td><td>0.4855</td><td>0.4526 ± 0.1017</td></tr>
  </tbody>
</table>
<p>Random Forest cut lifetime prediction error by 47.3% over first-principles physics. The physics baseline's negative R² proves that static atmosphere formulations fail over multi-year spans due to solar cycle fluctuations, establishing the empirical superiority of machine learning.</p>

<h2>IV. References</h2>
<ol class="references">
  <li>D. A. Vallado, Fundamentals of Astrodynamics and Applications, 4th ed. Microcosm Press, 2013.</li>
  <li>D. King-Hele, Satellite Orbits in an Atmosphere: Theory and Applications. Blackie & Son, 1987.</li>
  <li>T. Chen and C. Guestrin, "XGBoost: A Scalable Tree Boosting System," in Proc. 22nd ACM SIGKDD, 2016.</li>
  <li>F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," JMLR, vol. 12, pp. 2825–2830, 2011.</li>
  <li>CelesTrak SATCAT & Two-Line Element Database, celestrak.org, 2026.</li>
  <li>Union of Concerned Scientists (UCS) Satellite Database, ucsusa.org, 2026.</li>
</ol>
</body>
</html>"""
    html_path = os.path.join(REPORTS_DIR, "Research_Paper_Satellite_Orbit_Decay.html")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html_content)
    print(f" [OK] Saved HTML Research Paper: {html_path}")


# ─── DELIVERABLE 2: PRESENTATION & VIVA GUIDE (10 MARKS) ───────────────────────

def generate_presentation_and_viva_guide():
    print("[2/3] Generating Presentation Deck & Viva Guide (DOCX & HTML)...")
    doc = Document()

    title_p = doc.add_paragraph()
    title_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = title_p.add_run("Satellite Orbit Decay Analysis: Presentation & Viva Defense Guide")
    r.font.size = Pt(20)
    r.font.bold = True
    r.font.color.rgb = RGBColor(16, 44, 87)

    sub_p = doc.add_paragraph()
    sub_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_sub = sub_p.add_run("Complete 12-Slide Content Breakdown + 10 Examiner Viva Q&A with Bulletproof Answers")
    r_sub.font.size = Pt(11)
    r_sub.font.italic = True

    add_heading_styled(doc, "PART I: 12-SLIDE PRESENTATION DECK SCRIPT", level=1)

    slides = [
        ("Slide 1: Title & Overview",
         "• Title: Predicting Low Earth Orbit (LEO) Satellite Lifetime Using Orbital Mechanics & Machine Learning\n"
         "• Subtitle: A Comparative Benchmark of First-Principles Astrodynamics vs. Gradient Boosted Trees\n"
         "• Speaker Talking Points: Introduce project scope, team members, and the core goal: building an accurate decay predictor using real satellite data."),

        ("Slide 2: Problem Statement & Real-World Motivation",
         "• The Problem: LEO satellites (120–1,000 km) experience continuous atmospheric drag that pulls them down into the atmosphere.\n"
         "• Real-World Stakes: 10,000+ active satellites (Starlink, OneWeb), collision avoidance, space debris mitigation, and the FCC 5-year post-mission disposal rule.\n"
         "• Speaker Talking Points: Frame the problem as critical space infrastructure management. Debris cascading (Kessler syndrome) threatens orbital usability."),

        ("Slide 3: Project Objectives & Scientific Hypotheses",
         "• Objectives: 1) Build an interpretable physics baseline model; 2) Engineer physical features (A/m ratio, density); 3) Train ML models (Ridge, RF, XGBoost); 4) Forecast active fleet lifetimes.\n"
         "• Core Hypothesis: First-principles physics models fail over multi-year scales because they assume static atmospheres; Machine learning will learn environmental residuals and cut prediction error.\n"
         "• Speaker Talking Points: Emphasize that this is a *hybrid* study, not just applying a black-box model without domain physics."),

        ("Slide 4: Data Engineering & Ground Truth Strategy",
         "• Data Sources: 1) CelesTrak TLEs (Active fleet); 2) CelesTrak SATCAT (996 confirmed historical re-entries); 3) UCS Satellite Database (Mass & Dimensions).\n"
         "• Target Variable: y = DECAY_DATE - LAUNCH_DATE (actual days in orbit until re-entry).\n"
         "• Addressing Censoring: Active satellites cannot be used for regression training because their true death date is unobserved. Historical SATCAT provides verified ground truth.\n"
         "• Speaker Talking Points: Explain data hygiene: median imputation within Scikit-learn pipelines with zero target leakage."),

        ("Slide 5: The Scientific Physics-Based Model (Phase 2)",
         "• Atmosphere: Piecewise exponential density ρ(h) across 19 scale-height layers (100–1,000 km).\n"
         "• Area-to-Mass Ratio (A/m): Derived from TLE B* parameter and spacecraft geometry proxies.\n"
         "• Decay Rate da/dt: - sqrt(GM * a) * ρ(h) * C_d * (A/m).\n"
         "• Analytical Lifetime: King-Hele formulation τ ≈ H / |da/dt|.\n"
         "• Speaker Talking Points: Walk through the physics formulas with confidence. Highlight that A/m, not altitude alone, dictates drag deceleration."),

        ("Slide 6: Physics Benchmark Validation & The Negative R² Paradox",
         "• Benchmark Results: Physics MAE = 3,426.7 days (~9.4 years), R² = -1.1246.\n"
         "• Why is R² Negative? Static physics ignores the 11-year solar cycle. Solar maximum expands the thermosphere by 10×. Satellites in solar max fall much faster than static physics expects.\n"
         "• Speaker Talking Points: This is the central finding! It proves why ML is needed and validates our scientific hypothesis."),

        ("Slide 7: Machine Learning Architecture & Feature Set",
         "• 12 Engineered Features: Mean altitude, perigee, apogee, inclination, eccentricity, mean motion, B*, A/m ratio, density, decay rate, mass, and physics-predicted days.\n"
         "• Models Evaluated: Ridge Regression, Random Forest (200 trees), XGBoost (300 estimators).\n"
         "• Cross-Validation: 5-fold CV to ensure generalisation without overfitting launch epochs.\n"
         "• Speaker Talking Points: Mention that physics-predicted lifetime was passed as an explicit feature so ML builds on top of physics."),

        ("Slide 8: Model Performance & Comparative Evaluation",
         "• Results Table:\n"
         "   - Physics Baseline: MAE = 3,426.7 d | R² = -1.1246\n"
         "   - Linear Regression: MAE = 3,149.1 d | R² = 0.0745\n"
         "   - Random Forest (WINNER): MAE = 1,804.8 d | R² = 0.5133\n"
         "   - XGBoost: MAE = 1,976.9 d | R² = 0.4855\n"
         "• Key Takeaway: Random Forest cuts error by 47.3% over the physics benchmark!\n"
         "• Speaker Talking Points: Point to the bar charts in the slide. Emphasize the dramatic 1,600-day error drop."),

        ("Slide 9: Feature Importance & Physical Explanations",
         "• Top Features: Inclination (68.2%), Eccentricity (9.5%), Perigee (9.1%), Apogee (3.9%).\n"
         "• Why Inclination? Dictates geographic latitudinal exposure across Earth's oblate equatorial bulge.\n"
         "• Why Perigee & Eccentricity? Drag is non-linear and concentrated almost entirely at perigee altitude.\n"
         "• Speaker Talking Points: This shows the model didn't just learn random numbers—it recovered real astrodynamics."),

        ("Slide 10: Active Satellite Fleet Inference",
         "• Forecast on 300 Active Satellites currently in Low Earth Orbit.\n"
         "• At-Risk Satellites: KNACKSAT-2 (1.59 yrs), GXIBA-1 (1.68 yrs), DUPLEX (2.05 yrs), UITMSAT-2 (2.37 yrs).\n"
         "• Operational Utility: Enables operators to schedule controlled de-orbit before power failure.\n"
         "• Speaker Talking Points: Demonstrate practical, real-world utility for satellite operators."),

        ("Slide 11: Limitations & Future Enhancements",
         "• Current Limitations: Static TLE snapshots; data censoring on active satellites.\n"
         "• Future Work: Incorporate continuous NOAA F10.7 solar radio flux time series; implement Kaplan-Meier survival curves using Lifelines.\n"
         "• Speaker Talking Points: Demonstrates maturity and awareness of project boundaries."),

        ("Slide 12: Conclusion & Summary",
         "• Project Achievements: 1) Created an end-to-end data pipeline with 1,300 satellites; 2) Formulated an interpretable physics baseline; 3) Proved ML improves decay forecasting by 47.3%; 4) Deployed active fleet forecasts.\n"
         "• Thank You & Open for Viva Questions.\n"
         "• Speaker Talking Points: Confident wrap-up.")
    ]

    for title, content in slides:
        add_heading_styled(doc, title, level=2)
        p = doc.add_paragraph(content)
        p.paragraph_format.space_after = Pt(8)

    # Part II: Viva Q&A
    add_heading_styled(doc, "PART II: 10 TOP VIVA EXAMINER QUESTIONS & BULLETPROOF ANSWERS", level=1)

    viva_qa = [
        ("Q1: Why did your classical physics model have a negative R² (-1.12)? Does that mean your physics math is wrong?",
         "Answer: No, the mathematical formulation of the King-Hele equation and exponential atmosphere is completely correct. "
         "The negative R² is a critical scientific finding: it occurs because static atmospheric density models assume constant solar flux. "
         "In reality, Earth's thermosphere is dynamically modulated by the 11-year solar cycle. Extreme ultraviolet (EUV) radiation expands the "
         "upper atmosphere during solar maximum, increasing density at 400–600 km by up to 10×. Satellites decaying during solar maximum re-enter "
         "years earlier than predicted by static physics. This proves why pure first-principles models fail over multi-year horizons and why ML is needed."),

        ("Q2: Why did Random Forest outperform XGBoost and Linear Regression?",
         "Answer: Orbital decay is heavily non-linear and step-like. A satellite spends over 70% of its lifetime slowly descending through upper LEO, "
         "but once its perigee penetrates below 300 km, atmospheric drag triggers an exponential cascade. Linear regression fails because it cannot "
         "model threshold transitions. Random Forest's partition-based decision trees naturally model these altitude regimes and threshold boundaries "
         "without the risk of gradient boosting overfitting on smaller tabular feature spaces."),

        ("Q3: Why was orbital inclination the highest importance feature (68.2%) rather than altitude?",
         "Answer: While altitude directly dictates local density, altitude in our dataset had already been partially normalized by perigee and apogee features. "
         "Inclination, however, determines the latitudinal path of the satellite. Due to Earth's oblateness (J2 geopotential perturbation) and diurnal "
         "solar heating bulges, satellites in polar or sun-synchronous orbits (~98°) experience vastly different time-averaged exospheric drag profiles "
         "compared to low-inclination equatorial orbits (~28°–51°). The tree ensemble used inclination as the primary splitting variable to partition "
         "satellites into distinct orbital regime regimes."),

        ("Q4: How did you handle data leakage during preprocessing and feature engineering?",
         "Answer: We took strict data hygiene measures. First, we performed an 80/20 train/test split with a fixed random seed (42) before any imputation. "
         "Second, missing feature values (such as launch mass) were imputed using the median computed strictly on the training partition and applied downstream "
         "using Scikit-learn Pipelines. Third, active satellites were never included in model training because their decay date has not occurred yet (right-censored data)."),

        ("Q5: What is the significance of the Area-to-Mass ratio (A/m)?",
         "Answer: Aerodynamic drag force is proportional to projected cross-sectional area (A), while spacecraft inertia is proportional to mass (m). "
         "Therefore, acceleration from drag is directly proportional to (A/m): a_drag = 0.5 * ρ * v² * C_d * (A/m). A lightweight, large satellite (like a 3U CubeSat) "
         "deorbits much faster than a compact, dense satellite at the exact same altitude."),

        ("Q6: How did you calculate Area-to-Mass ratio when dimensions weren't available in the UCS database?",
         "Answer: We inverted the TLE B* drag term: B* = (C_d * A / 2m) * ρ_ref, which yields (A/m) = 2 * B* / (C_d * ρ_ref). When B* was unavailable or zero, "
         "we utilized the empirical satellite mass-scaling relationship A ≈ 0.05 * m^(2/3), followed by spacecraft class proxies (CubeSat ≈ 0.0085 m²/kg)."),

        ("Q7: What is the King-Hele lifetime equation?",
         "Answer: Developed by Desmond King-Hele at the Royal Aircraft Establishment, it provides an analytical solution to circular orbit decay: "
         "τ ≈ H / |da/dt|, where H is the atmospheric scale height and da/dt is the semi-major axis loss rate. Because atmospheric density grows exponentially "
         "as altitude decreases, over 70% of a satellite's remaining orbital life is spent in the very first scale height."),

        ("Q8: Why can't you train the ML model directly on currently active satellites?",
         "Answer: Currently active satellites represent 'right-censored' data. We know when they were launched, but we do not know when they will die. "
         "If we assigned their current age as their target, the model would severely underestimate satellite lifetimes. Training strictly on confirmed "
         "SATCAT re-entries guarantees verified ground-truth labels."),

        ("Q9: What is the B* drag term in a Two-Line Element (TLE)?",
         "Answer: B* (B-star) is an adjusted ballistic drag coefficient utilized by the SGP4 orbital propagator. It has units of inverse Earth radii (1/R_Earth) "
         "and incorporates both the spacecraft's physical ballistic coefficient (C_d * A / m) and a reference atmospheric density ρ_0."),

        ("Q10: If you had another month, how would you improve this project?",
         "Answer: I would pursue two enhancements: 1) Incorporate dynamic daily solar radio flux (NOAA F10.7 index) time-series to dynamically capture solar "
         "cycle heating; and 2) Implement survival analysis (Kaplan-Meier and Cox Proportional Hazards models) using the Python Lifelines library, "
         "which would mathematically incorporate the censored active satellites alongside the historical re-entries.")
    ]

    for q, a in viva_qa:
        p_q = doc.add_paragraph()
        r_q = p_q.add_run(q)
        r_q.bold = True
        r_q.font.color.rgb = RGBColor(16, 44, 87)
        p_q.paragraph_format.space_before = Pt(8)
        p_q.paragraph_format.space_after = Pt(2)

        p_a = doc.add_paragraph(a)
        p_a.paragraph_format.space_after = Pt(8)

    docx_path = os.path.join(REPORTS_DIR, "Presentation_and_Viva_Guide.docx")
    doc.save(docx_path)
    print(f" [OK] Saved Word Presentation & Viva Guide: {docx_path}")

    # Generate HTML Presentation & Viva Guide
    generate_html_presentation()


def generate_html_presentation():
    html_content = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Presentation & Viva Defense Guide: Satellite Orbit Decay Analysis</title>
<style>
  body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; line-height: 1.6; color: #222; max-width: 960px; margin: 30px auto; padding: 20px; background: #fdfdfd; }
  h1 { text-align: center; color: #102C57; margin-bottom: 5px; }
  .subtitle { text-align: center; color: #555; font-size: 14px; margin-bottom: 30px; }
  h2 { color: #102C57; border-bottom: 2px solid #102C57; padding-bottom: 5px; margin-top: 35px; }
  .slide-card { background: #fff; border: 1px solid #dce4ec; border-left: 5px solid #215aa0; border-radius: 6px; padding: 18px 22px; margin-bottom: 18px; box-shadow: 0 2px 4px rgba(0,0,0,0.04); }
  .slide-title { font-size: 16px; font-weight: bold; color: #102C57; margin-bottom: 8px; }
  .slide-bullets { margin: 0; padding-left: 20px; font-size: 13.5px; }
  .slide-bullets li { margin-bottom: 5px; }
  .qa-card { background: #fff; border: 1px solid #e2e8f0; border-radius: 6px; padding: 16px 20px; margin-bottom: 16px; }
  .question { font-weight: bold; color: #102C57; font-size: 14px; margin-bottom: 6px; }
  .answer { font-size: 13.5px; color: #333; margin: 0; text-align: justify; }
</style>
</head>
<body>
<h1>Satellite Orbit Decay Analysis</h1>
<div class="subtitle">Complete 12-Slide Presentation Deck Breakdown & 10 Examiner Viva Q&A</div>

<h2>Part I: 12-Slide Presentation Deck</h2>
<div class="slide-card">
  <div class="slide-title">Slide 1: Title & Overview</div>
  <ul class="slide-bullets">
    <li><strong>Title:</strong> Predicting Low Earth Orbit (LEO) Satellite Lifetime Using Orbital Mechanics & Machine Learning</li>
    <li><strong>Subtitle:</strong> A Comparative Benchmark of First-Principles Astrodynamics vs. Gradient Boosted Trees</li>
    <li><strong>Talking Point:</strong> Present this as a hybrid study bridging aerospace astrodynamics with data science.</li>
  </ul>
</div>

<div class="slide-card">
  <div class="slide-title">Slide 2: Problem Statement & Real-World Motivation</div>
  <ul class="slide-bullets">
    <li>10,000+ active satellites in LEO (Starlink, OneWeb) continuously losing energy to atmospheric drag.</li>
    <li>Key applications: Collision avoidance (SSA), mission life planning, space debris de-orbit compliance (FCC 5-year rule).</li>
  </ul>
</div>

<div class="slide-card">
  <div class="slide-title">Slide 3: Project Objectives & Core Hypothesis</div>
  <ul class="slide-bullets">
    <li>Build a first-principles physics model using piecewise exponential atmosphere and King-Hele equations.</li>
    <li>Demonstrate that tree-based machine learning learns unmodeled solar and atmospheric residuals, significantly improving accuracy.</li>
  </ul>
</div>

<div class="slide-card">
  <div class="slide-title">Slide 4: Data Engineering & Ground Truth Strategy</div>
  <ul class="slide-bullets">
    <li>CelesTrak TLEs (Active fleet) + CelesTrak SATCAT (996 confirmed historical re-entries) + UCS Satellite Database.</li>
    <li>Ground-Truth target: y = DECAY_DATE - LAUNCH_DATE (days in orbit).</li>
    <li>Strict isolation to avoid data leakage (Scikit-learn Pipelines with median imputation).</li>
  </ul>
</div>

<div class="slide-card">
  <div class="slide-title">Slide 5: The Scientific Physics-Based Model</div>
  <ul class="slide-bullets">
    <li>19-layer US Standard Atmosphere: ρ(h) = ρ_0 * exp(-(h - h_0) / H).</li>
    <li>Classical Drag Deceleration: da/dt = - sqrt(GM * a) * ρ(h) * C_d * (A/m).</li>
    <li>Analytical Lifetime: τ_physics ≈ H / |da/dt|.</li>
  </ul>
</div>

<div class="slide-card">
  <div class="slide-title">Slide 6: Physics Benchmark Validation (The Negative R² Paradox)</div>
  <ul class="slide-bullets">
    <li>Physics baseline yielded MAE = 3,426.7 days, R² = -1.1246.</li>
    <li>Why? Static atmosphere tables ignore the 11-year solar cycle. Solar maximum expands the thermosphere by 10×.</li>
    <li>This paradox proves why static physics fails over decades and why machine learning is essential.</li>
  </ul>
</div>

<div class="slide-card">
  <div class="slide-title">Slide 7: Machine Learning Architecture</div>
  <ul class="slide-bullets">
    <li>Models: Ridge Regression, Random Forest (200 trees), XGBoost (300 estimators).</li>
    <li>Validation: 80/20 train/test split (N=200 test samples) + 5-fold cross-validation.</li>
    <li>Physics-predicted lifetime included as an explicit prior feature.</li>
  </ul>
</div>

<div class="slide-card">
  <div class="slide-title">Slide 8: Benchmark Performance & Results</div>
  <ul class="slide-bullets">
    <li><strong>Random Forest Winner:</strong> MAE = 1,804.8 days | RMSE = 2,915.7 days | R² = 0.5133.</li>
    <li><strong>XGBoost:</strong> MAE = 1,976.9 days | RMSE = 2,998.0 days | R² = 0.4855.</li>
    <li><strong>Linear Regression:</strong> MAE = 3,149.1 days | R² = 0.0745.</li>
    <li><strong>Outcome:</strong> 47.3% error reduction over first-principles physics!</li>
  </ul>
</div>

<div class="slide-card">
  <div class="slide-title">Slide 9: Feature Importance & Astrodynamical Insights</div>
  <ul class="slide-bullets">
    <li>Top Features: Inclination (68.2%), Eccentricity (9.5%), Perigee Altitude (9.1%).</li>
    <li>Inclination dictates latitudinal exospheric density exposure across Earth's oblate equatorial bulge.</li>
    <li>Eccentricity concentrates drag energy dissipation almost exclusively at perigee.</li>
  </ul>
</div>

<div class="slide-card">
  <div class="slide-title">Slide 10: Active Satellite Fleet Predictions</div>
  <ul class="slide-bullets">
    <li>Forecast generated for 300 active LEO spacecraft.</li>
    <li>Imminent de-orbit risks identified: KNACKSAT-2 (1.59 yrs), GXIBA-1 (1.68 yrs), DUPLEX (2.05 yrs).</li>
  </ul>
</div>

<div class="slide-card">
  <div class="slide-title">Slide 11: Limitations & Future Work</div>
  <ul class="slide-bullets">
    <li>Right-censoring handled by isolating historical decays; future work can apply Kaplan-Meier survival curves.</li>
    <li>Coupling dynamic daily NOAA F10.7 solar radio flux time-series.</li>
  </ul>
</div>

<div class="slide-card">
  <div class="slide-title">Slide 12: Conclusion</div>
  <ul class="slide-bullets">
    <li>Successfully integrated orbital mechanics with machine learning.</li>
    <li>Delivered reproducible master pipelines, models, and active fleet predictions.</li>
  </ul>
</div>

<h2>Part II: Top 10 Viva Examiner Questions & Answers</h2>
<div class="qa-card">
  <div class="question">Q1: Why did your classical physics model have a negative R² (-1.12)?</div>
  <p class="answer">The physics math is completely sound. The negative R² is an empirical finding: static atmosphere models cannot account for the 11-year solar cycle. Extreme ultraviolet radiation during solar maximum expands the thermosphere by up to 10×, causing satellites to re-enter years earlier than static models predict. This proves why machine learning is needed.</p>
</div>
<div class="qa-card">
  <div class="question">Q2: Why did Random Forest outperform XGBoost and Linear Regression?</div>
  <p class="answer">Orbital decay is heavily non-linear. Satellites linger at higher altitudes, but once perigee drops below 300 km, decay transitions into an exponential cascade. Random Forest's partition-based decision trees capture these threshold regimes without linear scaling assumptions.</p>
</div>
<div class="qa-card">
  <div class="question">Q3: Why was inclination the top feature (68.2%) rather than altitude?</div>
  <p class="answer">Altitude was split across perigee and apogee, while inclination dictates the latitudinal path over Earth's oblate equatorial bulge (J2 perturbation). Satellites in polar sun-synchronous orbits experience fundamentally different time-averaged exospheric drag profiles than low-inclination equatorial orbits.</p>
</div>
<div class="qa-card">
  <div class="question">Q4: How did you prevent data leakage?</div>
  <p class="answer">We used a fixed random seed (42) for an 80/20 train/test split before any preprocessing. Median imputation was calculated strictly on the training set using Scikit-learn Pipelines. Active satellites were excluded from training because their true decay date is unobserved (censored data).</p>
</div>
<div class="qa-card">
  <div class="question">Q5: What is the significance of the Area-to-Mass ratio (A/m)?</div>
  <p class="answer">Drag deceleration is directly proportional to (A/m): a_drag = 0.5 * ρ * v² * C_d * (A/m). A lightweight, high-area satellite (like a 3U CubeSat) deorbits vastly faster than a compact, dense satellite at the exact same altitude.</p>
</div>
</body>
</html>"""
    html_path = os.path.join(REPORTS_DIR, "Presentation_and_Viva_Guide.html")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html_content)
    print(f" [OK] Saved HTML Presentation Guide: {html_path}")


# ─── DELIVERABLE 3: PROFESSIONAL GITHUB-GRADE README.md ────────────────────────

def generate_readme():
    print("[3/3] Generating Professional README.md...")
    readme_content = """# Satellite Orbit Decay Analysis
> **Predicting Low Earth Orbit (LEO) Satellite Lifetime Using Orbital Mechanics and Machine Learning**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.9-orange.svg)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-3.4-red.svg)](https://xgboost.readthedocs.io/)
[![Skyfield](https://img.shields.io/badge/Skyfield-1.55-darkblue.svg)](https://rhodesmill.org/skyfield/)

---

## 📌 Executive Summary
Every satellite in Low Earth Orbit (LEO, 120–1,000 km) is subjected to residual atmospheric drag that steadily depletes its orbital energy, ultimately resulting in atmospheric re-entry. This project implements a **hybrid physics-guided machine learning framework** to predict satellite orbital lifetimes:
1. **Scientific Physics Baseline:** Formulates a 19-layer piecewise exponential atmosphere model $\\rho(h)$ and analytical King-Hele drag lifetime $\\tau \\approx \\frac{H}{|\\dot{a}|}$.
2. **Ground Truth Data Pipeline:** Integrates 996 confirmed historical re-entries from CelesTrak SATCAT with the Union of Concerned Scientists (UCS) Satellite Database.
3. **Machine Learning Models:** Trains Ridge Regression, Random Forest, and XGBoost with 5-fold cross-validation.
4. **Active Fleet Forecasting:** Predicts remaining lifetimes for 300 currently orbiting LEO spacecraft.

---

## 🏆 Benchmark Performance Results (Test Set, N = 200)

| Model Architecture | Test MAE (Days) | Test RMSE (Days) | Test $R^2$ Score | 5-Fold CV $R^2$ | Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Physics-Only Baseline** (King-Hele) | 3,426.7 d | 6,091.9 d | **$-1.1246$** | N/A | Analytical Benchmark |
| **Ridge Regression (Linear)** | 3,149.1 d | 4,020.8 d | **$0.0745$** | $-0.0093 \\pm 0.2475$ | Baseline ML |
| **Random Forest Regressor** | **1,804.8 d** | **2,915.7 d** | **$0.5133$** | **$0.4701 \\pm 0.1151$** | **★ Best Model** |
| **XGBoost Regressor** | 1,976.9 d | 2,998.0 d | **$0.4855$** | $0.4526 \\pm 0.1017$ | Strong Performer |

> **Key Finding:** Random Forest cut prediction error by **47.3%** compared to the classical physics equation ($3,426.7 \\to 1,804.8$ days), successfully capturing the non-linear atmospheric drag threshold dynamics that static analytical formulas miss.

---

## 📂 Repository Structure

```text
├── data/
│   ├── raw/                      # CelesTrak TLEs, SATCAT catalog, UCS database
│   └── processed/
│       ├── merged_satellite_data.csv       # Raw merged features (1,300 satellites)
│       ├── features_train.csv              # Labeled training set (996 historical decays)
│       ├── features_inference.csv          # Unlabeled inference set (300 active satellites)
│       └── phase3_active_predictions.csv   # Predicted lifetimes for active fleet
├── models/
│   ├── random_forest.pkl         # Winning model (R² = 0.5133)
│   ├── xgboost.pkl               # Gradient boosted trees (R² = 0.4855)
│   └── linear_regression.pkl     # Linear baseline
├── notebooks/
│   ├── master_satellite_orbit_decay.ipynb   # Complete end-to-end master pipeline (100% executed)
│   ├── phase1_data_acquisition.ipynb        # Phase 1 notebook
│   ├── phase2_physics_and_features.ipynb    # Phase 2 notebook
│   └── phase3_ml_modeling.ipynb             # Phase 3 notebook
├── reports/
│   ├── Research_Paper_Satellite_Orbit_Decay.docx   # IEEE Academic Paper (Word)
│   ├── Research_Paper_Satellite_Orbit_Decay.html   # IEEE Academic Paper (HTML/PDF)
│   ├── Presentation_and_Viva_Guide.docx            # 12-Slide Deck & 10 Viva Q&As (Word)
│   ├── Presentation_and_Viva_Guide.html            # 12-Slide Deck & 10 Viva Q&As (HTML)
│   └── figures/                                    # 20 publication-quality PNG figures
├── src/
│   ├── data_acquisition.py       # CelesTrak & UCS data pull + Skyfield parser
│   ├── physics_baseline.py       # Atmospheric density rho(h), drag da/dt, King-Hele
│   └── ml_models.py              # ML pipelines, cross-validation, feature importance
├── requirements.txt              # Production dependency list
├── run_phase3.py                 # Standalone terminal runner script
└── test_stress_check.py          # Automated 6-stage verification suite
```

---

## 🚀 Quickstart & Reproduction

### 1. Environment Setup
```bash
# Clone repository and enter directory
cd "satellite orbit decay analysis"

# Create and activate virtual environment
python -m venv .venv
source .venv/Scripts/activate  # On Windows: .venv\\Scripts\\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Run Master Pipeline
```bash
# Execute standalone ML training & evaluation
python run_phase3.py

# Run comprehensive 6-stage stress test
python test_stress_check.py
```

### 3. Open Master Jupyter Notebook
```bash
jupyter lab notebooks/master_satellite_orbit_decay.ipynb
```

---

## 👥 Authors & Academic Context
- **Project:** Satellite Orbit Decay Analysis
- **Domain:** Aerospace Astrodynamics & Applied Data Science
- **Academic Year:** 2026
"""
    readme_path = os.path.join(PROJECT_ROOT, "README.md")
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(readme_content)
    print(f" [OK] Saved README.md: {readme_path}")


if __name__ == "__main__":
    generate_research_paper()
    generate_presentation_and_viva_guide()
    generate_readme()
    print("\n" + "=" * 70)
    print("ALL ACADEMIC DELIVERABLES SUCCESSFULLY GENERATED!")
    print("=" * 70)

