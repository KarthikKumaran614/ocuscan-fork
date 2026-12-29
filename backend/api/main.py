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

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.image_validator import validate_image
from utils.predictor import OcuScanPredictor
from segmentation import VesselSegmentor, OpticDiscSegmentor, LesionDetector, RetinalPreprocessor
from morphometrics import TortuosityAnalyzer, FractalAnalyzer, BifurcationAnalyzer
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
vessel_segmentor = VesselSegmentor()
optic_disc_segmentor = OpticDiscSegmentor()
lesion_detector = LesionDetector()
tortuosity_analyzer = TortuosityAnalyzer()
fractal_analyzer = FractalAnalyzer()
bifurcation_analyzer = BifurcationAnalyzer()
dr_grader = DiabeticRetinopathyGrader()
glaucoma_assessor = GlaucomaAssessor()
hypertensive_grader = HypertensiveRetinopathyGrader()
init_db()
print("[STARTUP] All engines & database initialized successfully!")


@app.get("/")
def root():
    return {
        "service": "OcuScan Clinical Workstation API",
        "version": "2.0.0",
        "status": "online",
        "capabilities": [
            "Dual-Head Cardio-Renal Risk Prediction (EfficientNet-B4)",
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
        "deep_learning_backbone": "EfficientNet-B4 Dual-Head",
        "segmentation_engine": "Vessel UNet / Frangi + Optic Disc Classical/DeepLab",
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
    blood_pressure: str = Form(None)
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

        # 3. Computer Vision, Segmentation & Morphometrics (Primary Left Eye)
        # Decode BGR image for OpenCV processing
        nparr = np.frombuffer(left_bytes, np.uint8)
        img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img_bgr is None:
            # Fallback placeholder if decode fails
            img_bgr = np.zeros((512, 512, 3), dtype=np.uint8)

        # Standardize working resolution for smooth processing
        h_orig, w_orig = img_bgr.shape[:2]
        if max(h_orig, w_orig) > 768:
            scale = 768 / max(h_orig, w_orig)
            img_bgr_cv = cv2.resize(img_bgr, (int(w_orig * scale), int(h_orig * scale)))
            _, buf = cv2.imencode(".png", img_bgr_cv)
            cv_bytes = buf.tobytes()
        else:
            img_bgr_cv = img_bgr
            cv_bytes = left_bytes

        # A. Vessel Segmentation & Skeleton
        v_res = vessel_segmentor.segment(cv_bytes)
        vessel_mask = v_res.get("binary_mask")
        skeleton = v_res.get("skeleton")

        # B. Optic Disc & Cup Segmentation (CDR, ISNT rule)
        od_res = optic_disc_segmentor.segment(cv_bytes)
        disc_mask = od_res.get("disc_mask")

        # C. Multi-Lesion Detection (MAs, HEs, EXs, CWS)
        lesion_res = lesion_detector.detect_lesions(img_bgr_cv, vessel_mask, disc_mask)

        # D. Vascular Morphometrics
        tort_res = tortuosity_analyzer.analyze(vessel_mask, skeleton)
        fractal_res = fractal_analyzer.analyze(vessel_mask)
        bif_res = bifurcation_analyzer.analyze(vessel_mask, skeleton)

        # 4. Multimodal Deep Learning Prediction (Heart & Kidney + GradCAM)
        ai_res = predictor.predict(
            left_bytes=left_bytes,
            right_bytes=right_bytes,
            age=age,
            gender=gender,
            blood_pressure=blood_pressure,
            diabetes=diabetes,
            smoking=smoking,
            family_history=family_history,
            lesion_count=lesion_res.get("total_lesion_count", 0),
            tortuosity=tort_res.get("mean_arc_to_chord_ratio", 1.05),
            fractal_dim=fractal_res.get("fractal_dimension", 1.42)
        )

        morph_combined = {
            "tortuosity_score": tort_res.get("tortuosity_score", 0.0),
            "mean_arc_to_chord_ratio": tort_res.get("mean_arc_to_chord_ratio", 1.0),
            "fractal_dimension": fractal_res.get("fractal_dimension", 1.42),
            "vessel_density": v_res.get("vessel_density", 0.12),
            "mean_murray_law_ratio": bif_res.get("mean_murray_law_ratio", 1.0),
            "branching_angle_status": bif_res.get("branching_angle_status", "Normal")
        }

        # 5. Clinical Diagnostic Grading
        # Diabetic Retinopathy (ETDRS 0-4)
        dr_res = dr_grader.grade(lesion_res, morph_combined)

        # Glaucoma Suspect Evaluation
        glaucoma_res = glaucoma_assessor.evaluate(od_res)

        # Hypertensive Retinopathy (KWB I-IV)
        htn_res = hypertensive_grader.grade(tort_res, bif_res, lesion_res, od_res)

        # 6. Overall Clinical Triage Status
        # Determine highest urgency across all specialties
        urgencies = [
            dr_res.get("clinical_urgency", "Routine"),
            glaucoma_res.get("clinical_urgency", "Routine"),
            htn_res.get("clinical_urgency", "Routine"),
            "High Risk" if ai_res["heart_risk"]["label"] == "HIGH" or ai_res["kidney_risk"]["label"] == "HIGH" else "Routine"
        ]
        
        if any("Critical" in u or "EMERGENCY" in u for u in urgencies):
            overall_triage = "CRITICAL / EMERGENCY ACTION"
            triage_badge = "CRITICAL"
        elif any("High" in u or "Elevated" in u for u in urgencies):
            overall_triage = "PRIORITY CLINICAL EVALUATION"
            triage_badge = "HIGH PRIORITY"
        elif any("Moderate" in u for u in urgencies):
            overall_triage = "MONITORING RECOMMENDED"
            triage_badge = "MODERATE"
        else:
            overall_triage = "ROUTINE ANNUAL SCREENING"
            triage_badge = "NORMAL"

        # 7. Format Biomarkers Table with Reference Ranges
        cdr_val = od_res.get("cdr", 0.38)
        vcdr_val = od_res.get("vcdr", 0.40)
        avr_val = htn_res.get("estimated_avr_ratio", 0.68)
        frac_val = fractal_res.get("fractal_dimension", 1.42)
        tort_val = tort_res.get("mean_arc_to_chord_ratio", 1.06)

        biomarkers = [
            {
                "parameter": "Cup-to-Disc Ratio (CDR)",
                "category": "Glaucoma Biomarker",
                "value": f"{round(cdr_val, 2)}",
                "reference_range": "< 0.50",
                "status": "Elevated" if cdr_val >= 0.50 else "Normal",
                "significance": "Optic nerve cupping and loss of neuroretinal rim tissue"
            },
            {
                "parameter": "Vertical CDR (VCDR)",
                "category": "Glaucoma Biomarker",
                "value": f"{round(vcdr_val, 2)}",
                "reference_range": "< 0.50",
                "status": "Suspicious" if vcdr_val >= 0.60 else ("Elevated" if vcdr_val >= 0.50 else "Normal"),
                "significance": "Vertical neuroretinal rim thinning (ISNT rule violation indicator)"
            },
            {
                "parameter": "Arteriole-to-Venule Ratio (AVR)",
                "category": "Hypertension & Stroke Biomarker",
                "value": f"{round(avr_val, 2)}",
                "reference_range": "0.67 - 0.75",
                "status": "Severe Attenuation" if avr_val < 0.55 else ("Moderate Narrowing" if avr_val < 0.65 else "Normal"),
                "significance": "Generalized retinal arteriolar narrowing reflecting systemic vascular remodeling"
            },
            {
                "parameter": "Vascular Fractal Dimension (Df)",
                "category": "Microvascular Complexity",
                "value": f"{round(frac_val, 3)}",
                "reference_range": "1.40 - 1.50",
                "status": "Vascular Sparse" if frac_val < 1.38 else "Normal Complexity",
                "significance": "Box-counting branching complexity; rarefaction is linked to diabetes and renal decline"
            },
            {
                "parameter": "Mean Vessel Tortuosity",
                "category": "Hemodynamic Stress",
                "value": f"{round(tort_val, 3)}",
                "reference_range": "< 1.12",
                "status": "Elevated Curvature" if tort_val >= 1.12 else "Normal",
                "significance": "Vascular twisting driven by elevated hydrostatic pressure and arterial stiffness"
            },
            {
                "parameter": "Total Retinal Lesions",
                "category": "Diabetic & Vascular Pathology",
                "value": f"{lesion_res.get('total_lesion_count', 0)} detected",
                "reference_range": "0 lesions",
                "status": "Pathological" if lesion_res.get("total_lesion_count", 0) > 0 else "Clear",
                "significance": f"MAs: {lesion_res.get('microaneurysms_count', 0)} | HEs: {lesion_res.get('hemorrhages_count', 0)} | EXs: {lesion_res.get('hard_exudates_count', 0)} | CWS: {lesion_res.get('cotton_wool_spots_count', 0)}"
            }
        ]

        # Raw left eye to base64 for direct browser overlay rendering
        _, raw_buf = cv2.imencode(".png", img_bgr_cv)
        raw_b64 = base64.b64encode(raw_buf).decode("utf-8")

        response_payload = {
            "triage_summary": {
                "overall_status": overall_triage,
                "badge": triage_badge,
                "timestamp": None  # Will be stamped on client
            },
            "systemic_risk": {
                "heart_risk": ai_res["heart_risk"],
                "kidney_risk": ai_res["kidney_risk"]
            },
            "ophthalmic_diagnoses": {
                "diabetic_retinopathy": dr_res,
                "glaucoma": glaucoma_res,
                "hypertensive_retinopathy": htn_res
            },
            "lesion_breakdown": lesion_res,
            "biomarkers": biomarkers,
            "visual_layers": {
                "raw_fundus": f"data:image/png;base64,{raw_b64}",
                "gradcam_heart": f"data:image/png;base64,{ai_res['heart_risk'].get('gradcam')}",
                "gradcam_kidney": f"data:image/png;base64,{ai_res['kidney_risk'].get('gradcam')}",
                "vessel_overlay": f"data:image/png;base64,{v_res.get('overlay_b64')}",
                "optic_disc_overlay": f"data:image/png;base64,{od_res.get('overlay_b64')}",
                "lesion_overlay": lesion_res.get("overlay_image_base64")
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
                "blood_pressure": blood_pressure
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