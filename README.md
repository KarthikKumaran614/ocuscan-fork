# OcuScan | Clinical AI Diagnostic Workstation

[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688?logo=fastapi)](https://fastapi.tiangolo.com/)
[![PyTorch](https://img.shields.io/badge/AI-PyTorch%20%7C%20EfficientNet--B4-EE4C2C?logo=pytorch)](https://pytorch.org/)
[![React](https://img.shields.io/badge/Frontend-React%2019-61DAFB?logo=react)](https://react.dev/)
[![Compliance](https://img.shields.io/badge/Clinical-ETDRS%20%7C%20KWB%20%7C%20ISNT-10B981)](#clinical-specifications)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**OcuScan** is an AI-powered ophthalmic and systemic clinical screening workstation. By analyzing bilateral non-mydriatic fundus images alongside patient electronic health records (EHR), OcuScan screens for **5 major ocular and systemic pathologies in under 60 seconds**.

---

## Key Capabilities & Disease Coverage

| Condition | Diagnostic Standard | Key Quantified Biomarkers |
| :--- | :--- | :--- |
| **Diabetic Retinopathy (DR)** | ETDRS 5-Stage Scale (Grades 0–4) | Microaneurysms, Hemorrhages, Hard Exudates, Cotton Wool Spots |
| **Glaucoma Suspect** | Optic Nerve Head Morphometry | Cup-to-Disc Ratio (CDR), Vertical CDR, Quadrant ISNT Rule Compliance |
| **Hypertensive Retinopathy** | Keith-Wagener-Barker (KWB I–IV) | Arteriole-to-Venule Ratio (AVR), Arteriolar Attenuation, AV Nicking |
| **Cardiovascular Risk** | EfficientNet-B4 Neural Fusion | 10-Year Microvascular CVD Stress Index (**AUC: 0.907**) |
| **Chronic Kidney Disease** | Retinal Microangiopathy | Microvascular Rarefaction & Structural Complexity (**AUC: 0.865**) |

---

## Architectural Highlights

- **Multimodal Neural Fusion**: Fuses bilateral (OD + OS) retinal feature embeddings with tabular clinical covariates (age, sex, systolic/diastolic blood pressure, BMI, diabetes, and smoking status).
- **Vascular Morphometrics Suite**:
  - **Minkowski-Bouligand Fractal Dimension ($D_f$)**: Quantifies retinal vascular branching complexity via box-counting algorithm.
  - **Arc-to-Chord Vessel Tortuosity**: Measures vascular elongation and hydrostatic hemodynamic stress.
  - **Bifurcation Geometry**: Verifies biofluidic compliance according to Murray’s minimum work law ($d_0^3 = d_1^3 + d_2^3$).
- **Interactive Multi-Layer Clinical Viewer**: Allows clinicians to inspect segmented vessels, optic disc/cup contours, segmented lesions, and task-specific **GradCAM** attention maps.
- **One-Click Clinical Dossier Export**: Formatted printable PDF diagnostic report complete with patient demographics, biomarker matrix, and physician sign-off block.

---

## Project Structure

```
ocuscan/
├── backend/
│   ├── api/
│   │   └── main.py                   # FastAPI server & pipeline orchestrator
│   ├── diagnosis/
│   │   ├── dr_grader.py              # ETDRS Diabetic Retinopathy grader
│   │   ├── glaucoma_assessor.py      # CDR & ISNT glaucoma evaluator
│   │   └── hypertensive_grader.py    # Keith-Wagener-Barker hypertension grader
│   ├── model/
│   │   ├── model_config.json         # EfficientNet-B4 metadata & AUC benchmarks
│   │   └── ocuscan_best.pth          # PyTorch trained model weights
│   ├── morphometrics/
│   │   ├── bifurcation.py            # Branching geometry & Murray's Law
│   │   ├── fractal_analysis.py       # Box-counting fractal dimension
│   │   └── tortuosity.py             # Arc-to-chord curvature index
│   ├── segmentation/
│   │   ├── lesion_detector.py        # Microaneurysms, HEs, Exudates, CWS
│   │   ├── optic_disc_segmentor.py   # Cup & disc segmentation (CDR)
│   │   ├── preprocessing.py          # FOV circular masking & CLAHE enhancement
│   │   └── vessel_segmentor.py       # Attention U-Net / Frangi vessel filter
│   └── utils/
│       ├── image_validator.py        # Pre-screening quality & contrast validator
│       └── predictor.py              # Multimodal inference & GradCAM generator
└── frontend/
    └── ocuscan-app/                  # React 19 Clinical Workstation Dashboard
        ├── public/samples/           # Pitch demo retinal fundus cases
        └── src/
            ├── components/           # ClinicalNavbar & UI components
            └── pages/                # Landing, Capture, Form, Analysing, Results
```

---

## Quick Start (Local Setup)

### 1. Backend Server (FastAPI)
```bash
cd backend
# Activate virtual environment
.\venv\Scripts\activate

# Start API with live reloading
uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
```
Backend will be live at `http://127.0.0.1:8000` (Interactive Swagger docs at `http://127.0.0.1:8000/docs`).

### 2. Frontend Workstation (React)
```bash
cd frontend/ocuscan-app
npm start
```
Frontend will be live at `http://localhost:3000`.

---

## Pitch Presentation Shortcuts

The application includes built-in quick presets designed for live medical presentations:
- **Instant Pitch Demo Button**: Located on the landing page and navigation bar; preloads verified bilateral scans and EHR data.
- **Interactive Layer Inspection**: Toggle between raw scan, vessel segmentation, optic disc contour, multi-lesion highlights, and GradCAM attention heatmaps.
- **One-Click Medical Dossier Export**: Generate and print an official clinical A4 screening report with ICD-10 diagnostic coding.

---

## Clinical References
- *Early Treatment Diabetic Retinopathy Study (ETDRS) Report No. 10.* Ophthalmology. 1991.
- *Keith NM, Wagener HP, Barker NW. Some different types of essential hypertension: their course and prognosis.* Am J Med Sci. 1939.
- *Jonas JB, et al. Optic disc and neuroretinal rim in glaucoma.* Br J Ophthalmol. 1988.
- *Knudtson MD, et al. Revised formulas for summarizing retinal vessel diameters.* Curr Eye Res. 2003.
