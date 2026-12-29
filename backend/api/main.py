import sys
import os
import io
import base64
import numpy as np
import cv2
from PIL import Image
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.concurrency import run_in_threadpool

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.image_validator import validate_image
from utils.predictor import OcuScanPredictor, parse_blood_pressure
from segmentation import VesselSegmentor, OpticDiscSegmentor, LesionDetector, RetinalPreprocessor
from morphometrics import (TortuosityAnalyzer, FractalAnalyzer, BifurcationAnalyzer,
                           VesselCalibreAnalyzer, camera_fov_degrees)
from analysis.pipeline import EyePipeline
from diagnosis.dr_grader import DiabeticRetinopathyGrader
from diagnosis.glaucoma_assessor import GlaucomaAssessor
from diagnosis.hypertensive_grader import HypertensiveRetinopathyGrader
from database import init_db, save_diagnostic_report, get_all_reports, get_report_by_id, delete_report, get_clinical_stats

app = FastAPI(
    title="OcuScan Clinical Diagnostic API",
    description="Multimodal Retinal Diagnostic Engine for Ophthalmic & Systemic Triage",
    version="2.0.0"
)

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize models and analyzers once on startup
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "model", "ocuscan_best.pth")

print("[STARTUP] Loading OcuScan AI & Clinical Engines...")
predictor = OcuScanPredictor(MODEL_PATH)
# Trained segmentation weights are used when present in model/ (see
# tools/train_vessel_unet.py and tools/train_disc_cup.py); otherwise the
# classical methods run, and /health and every report say which.
VESSEL_MODEL = os.path.join(BASE_DIR, "model", "vessel_unet.pth")
DISC_MODEL = os.path.join(BASE_DIR, "model", "disc_cup_unet.pth")
vessel_segmentor = VesselSegmentor(VESSEL_MODEL)
optic_disc_segmentor = OpticDiscSegmentor(DISC_MODEL)
lesion_detector = LesionDetector()
tortuosity_analyzer = TortuosityAnalyzer()
fractal_analyzer = FractalAnalyzer()
bifurcation_analyzer = BifurcationAnalyzer()
dr_grader = DiabeticRetinopathyGrader()
glaucoma_assessor = GlaucomaAssessor()
hypertensive_grader = HypertensiveRetinopathyGrader()
calibre_analyzer = VesselCalibreAnalyzer()
eye_pipeline = EyePipeline(vessel_segmentor, optic_disc_segmentor, lesion_detector, tortuosity_analyzer,
                           fractal_analyzer, bifurcation_analyzer, calibre_analyzer, dr_grader,
                           glaucoma_assessor, hypertensive_grader)
init_db()
print("[STARTUP] All engines & database initialized successfully!")


@app.get("/")
def root():
    return {
        "service": "OcuScan Clinical Workstation API",
        "version": "2.0.0",
        "status": "online",
        "capabilities": [
            "Cardio-renal risk-factor burden (rule-based) with dual-eye EfficientNet-B4 research output (uncalibrated)",
            "ETDRS Diabetic Retinopathy Grading (5-Stage)",
            "Glaucoma Suspect Evaluation (CDR & ISNT Rule)",
            "Keith-Wagener-Barker Hypertensive Retinopathy Grading",
            "Vessel & Optic Disc Segmentation",
            "Multi-Lesion Detection (MAs, HEs, EXs, CWS)",
            "Vascular Morphometrics (Fractal Df, Tortuosity, Bifurcation)"
        ]
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "deep_learning_backbone": f"{predictor.model_name} dual-eye ({predictor.img_size}px), metrics unverified",
        "vessel_segmentation": vessel_segmentor.model_info,
        "optic_disc_segmentation": optic_disc_segmentor.model_info,
        "lesion_detection": {"method": "classical"},
        "vessel_calibre": {"method": "classical (FWHM widths, 2-means artery/vein, revised Knudtson)"},
        "diagnostics_ready": True
    }


@app.post("/validate-image")
async def validate(file: UploadFile = File(...)):
    image_bytes = await file.read()
    result = validate_image(image_bytes)
    return JSONResponse(content=result)


@app.post("/predict")
async def predict(
    left_eye: UploadFile = File(...),
    right_eye: UploadFile = File(...),
    age: int = Form(...),
    gender: str = Form(...),
    smoking: str = Form("never"),
    alcohol: str = Form("never"),
    family_history: bool = Form(False),
    diabetes: bool = Form(False),
    height: float = Form(None),
    weight: float = Form(None),
    blood_pressure: str = Form(None),
    diabetes_type: str = Form("unknown"),
    patient_id: str = Form(None)
):
    try:
        # 1. Read image streams
        left_bytes = await left_eye.read()
        right_bytes = await right_eye.read()

        # 2. Pre-screen image quality
        left_val = validate_image(left_bytes)
        if not left_val.get("valid", True):
            return JSONResponse(
                status_code=422,
                content={"error": f"Left Eye: {left_val.get('reason', 'Image rejected during clinical pre-screening')}"}
            )

        right_val = validate_image(right_bytes)
        if not right_val.get("valid", True):
            return JSONResponse(
                status_code=422,
                content={"error": f"Right Eye: {right_val.get('reason', 'Image rejected during clinical pre-screening')}"}
            )

        # 3. Full analysis of BOTH eyes (segmentation, lesions, morphometrics,
        #    vessel calibre, grading). Runs in a worker thread so the server
        #    keeps answering other requests while the CPU-heavy work runs.
        sbp, dbp = parse_blood_pressure(blood_pressure)
        patient = {"diabetes": diabetes, "diabetes_type": diabetes_type, "systolic": sbp, "diastolic": dbp}

        def run_analysis():
            left = eye_pipeline.analyse_eye(left_bytes, "left", patient)
            right = eye_pipeline.analyse_eye(right_bytes, "right", patient)
            return left, right, eye_pipeline.combine(left, right, patient)

        try:
            left_res, right_res, combined = await run_in_threadpool(run_analysis)
        except ValueError as decode_err:
            return JSONResponse(status_code=422, content={"error": str(decode_err)})

        dr_res = combined["diabetic_retinopathy"]
        glaucoma_res = combined["glaucoma"]
        htn_res = combined["hypertensive_retinopathy"]

        # 4. Systemic risk: rule-based risk-factor burden (shown as the score)
        #    plus the neural network's raw, uncalibrated output and GradCAM
        #    heatmaps for both eyes computed on the patient's real inputs.
        ai_res = await run_in_threadpool(
            predictor.predict, left_bytes, right_bytes, age, gender, blood_pressure, diabetes,
            smoking, family_history, height, weight, dr_res.get("dr_grade"))

        # 5. Overall triage: highest numeric urgency across specialties and eyes
        #    (0 routine, 1 monitor/review, 2 refer, 3 urgent, 4 emergency).
        #    A high risk-factor burden calls for a risk assessment (refer); the
        #    uncalibrated network output never drives triage.
        systemic_level = 2 if (ai_res["heart_risk"]["label"] == "HIGH" or
                               ai_res["kidney_risk"]["label"] == "HIGH") else 0
        level = max(dr_res.get("urgency_level", 0), glaucoma_res.get("urgency_level", 0),
                    htn_res.get("urgency_level", 0), systemic_level)
        overall_triage, triage_badge = {
            4: ("CRITICAL / EMERGENCY ACTION", "CRITICAL"),
            3: ("PRIORITY CLINICAL EVALUATION", "HIGH PRIORITY"),
            2: ("SPECIALIST REFERRAL RECOMMENDED", "MODERATE"),
            1: ("MONITORING / IMAGE REVIEW RECOMMENDED", "MODERATE"),
            0: ("ROUTINE ANNUAL SCREENING", "NORMAL"),
        }[level]

        def layers(res, suffix):
            return {f"{k}{suffix}": v for k, v in res["_layers"].items()}

        per_eye = {side: {k: v for k, v in res.items() if k != "_layers"}
                   for side, res in (("left", left_res), ("right", right_res))}

        response_payload = {
            "triage_summary": {
                "overall_status": overall_triage,
                "badge": triage_badge,
                "timestamp": None  # Will be stamped on client
            },
            "systemic_risk": {
                "heart_risk": {k: v for k, v in ai_res["heart_risk"].items() if not k.startswith("gradcam")},
                "kidney_risk": {k: v for k, v in ai_res["kidney_risk"].items() if not k.startswith("gradcam")},
                "model_info": ai_res["model_info"]
            },
            # Patient level = worse eye; each eye's own result is under per_eye
            "ophthalmic_diagnoses": {
                "diabetic_retinopathy": dr_res,
                "glaucoma": glaucoma_res,
                "hypertensive_retinopathy": htn_res
            },
            "per_eye": per_eye,
            "lesion_breakdown": combined["lesion_breakdown"],
            "biomarkers": combined["biomarkers"],
            "analysis_warnings": combined["warnings"],
            "engines": {
                "vessel_segmentation": vessel_segmentor.model_info["method"],
                "optic_disc_segmentation": optic_disc_segmentor.model_info["method"],
                "lesion_detection": "classical",
                "vessel_calibre": "classical",
            },
            "scale": {
                "basis": f"{camera_fov_degrees():g}-degree camera field at ~288 µm of retina per degree (approximate)",
                "um_per_px_left": left_res["measurements"]["um_per_px"],
                "um_per_px_right": right_res["measurements"]["um_per_px"],
            },
            "visual_layers": {
                **layers(left_res, ""),
                **layers(right_res, "_right"),
                # Heatmaps for both eyes; each uses the other eye and the real age/sex
                "gradcam_heart": f"data:image/png;base64,{ai_res['heart_risk'].get('gradcam')}",
                "gradcam_kidney": f"data:image/png;base64,{ai_res['kidney_risk'].get('gradcam')}",
                "gradcam_heart_right": f"data:image/png;base64,{ai_res['heart_risk'].get('gradcam_right')}",
                "gradcam_kidney_right": f"data:image/png;base64,{ai_res['kidney_risk'].get('gradcam_right')}",
            },
            "metadata": {
                "age": age,
                "gender": gender,
                "smoking": smoking,
                "alcohol": alcohol,
                "family_history": family_history,
                "diabetes": diabetes,
                "height": height,
                "weight": weight,
                "blood_pressure": blood_pressure,
                "diabetes_type": diabetes_type if diabetes else None,
                "patientId": patient_id,
                "analysed_eyes": ["left", "right"]
            }
        }

        # Persist report in clinical database
        try:
            report_id = save_diagnostic_report(response_payload)
            response_payload["metadata"]["report_id"] = report_id
        except Exception as db_err:
            print(f"[DATABASE WARNING] Failed to persist report: {db_err}")

        return JSONResponse(content=response_payload)

    except Exception as e:
        import traceback
        traceback.print_exc()
        return JSONResponse(
            status_code=500,
            content={"error": f"Internal Diagnostic Pipeline Error: {str(e)}"}
        )


@app.get("/api/reports")
def list_reports(q: str = None):
    """Retrieve list of patient diagnostic reports from SQLite."""
    try:
        reports = get_all_reports(search_query=q)
        return {"reports": reports, "count": len(reports)}
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.get("/api/reports/{report_id}")
def get_report(report_id: int):
    """Retrieve full diagnostic JSON for a single report."""
    try:
        report = get_report_by_id(report_id)
        if not report:
            return JSONResponse(status_code=404, content={"error": "Report not found"})
        return report
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.delete("/api/reports/{report_id}")
def remove_report(report_id: int):
    """Delete a screening report."""
    try:
        success = delete_report(report_id)
        if not success:
            return JSONResponse(status_code=404, content={"error": "Report not found"})
        return {"success": True, "message": f"Report {report_id} deleted"}
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.get("/api/stats")
def stats():
    """Retrieve aggregate screening statistics."""
    try:
        return get_clinical_stats()
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})