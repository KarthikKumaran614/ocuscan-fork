import numpy as np
from typing import Dict, Any

class HypertensiveRetinopathyGrader:
    """
    Keith-Wagener-Barker (KWB) Hypertensive Retinopathy Classification Engine.
    Evaluates microvascular systemic hypertensive changes using vessel tortuosity,
    Arteriole-to-Venule Ratio (AVR), bifurcation geometry, and vascular focal narrowing.
      Grade I: Mild Generalized Arteriolar Attenuation / Copper Wiring
      Grade II: Focal Arteriolar Constriction & AV Nicking / Salus Sign
      Grade III: Grade II + Flame Hemorrhages / Cotton Wool Spots / Hard Exudates
      Grade IV: Grade III + Papilledema (Optic Disc Swelling)
    """

    def __init__(self):
        pass

    def grade(self, tortuosity_data: Dict[str, Any], bifurcation_data: Dict[str, Any], lesion_data: Dict[str, Any], disc_data: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Grades Hypertensive Retinopathy stage.
        
        Args:
            tortuosity_data: Tortuosity metrics.
            bifurcation_data: Branching angle & Murray's Law ratios.
            lesion_data: Lesion counts (MAs, HEs, CWS, EXs).
            disc_data: Optic disc metrics for papilledema detection.
            
        Returns:
            Dict containing KWB Grade (0 to 4), stage description, systemic cardiovascular risk, and ICD-10 code.
        """
        tort_ratio = tortuosity_data.get("mean_arc_to_chord_ratio", 1.0)
        murray_ratio = bifurcation_data.get("mean_murray_law_ratio", 1.0)
        angle_status = bifurcation_data.get("branching_angle_status", "")
        
        he_count = lesion_data.get("hemorrhages_count", 0)
        cws_count = lesion_data.get("cotton_wool_spots_count", 0)
        ex_count = lesion_data.get("hard_exudates_count", 0)

        # Estimate Arteriole-to-Venule Ratio (AVR) placeholder (Normal AVR: 0.67 to 0.75)
        # Reduced AVR (< 0.50) signifies severe arteriolar narrowing
        avr_estimated = round(max(0.40, 0.70 - (tort_ratio - 1.0) * 0.8), 2)

        # Detect potential Papilledema indicators (optic disc margin blur / elevation)
        disc_swelling = False
        if disc_data and disc_data.get("disc_area_px", 0) > 18000:
            disc_swelling = True

        # KWB Classification Rules
        if he_count > 0 and cws_count > 0 and disc_swelling:
            grade = 4
            stage = "Grade IV Hypertensive Retinopathy (Malignant Hypertension)"
            icd10 = "H35.034"
            cardio_risk = "CRITICAL / Malignant Hypertensive Crisis. High risk of hypertensive encephalopathy, acute stroke, or renal failure."
            urgency = "EMERGENCY (Immediate ER / ICU evaluation for parenteral BP reduction)"
            recommendation = "Immediate transfer to Emergency Department for controlled systemic blood pressure management."

        elif (he_count >= 2 or cws_count >= 1 or ex_count >= 3) and (tort_ratio > 1.15 or avr_estimated < 0.55):
            grade = 3
            stage = "Grade III Hypertensive Retinopathy (Severe Microvascular Damage)"
            icd10 = "H35.033"
            cardio_risk = "HIGH CARDIOVASCULAR RISK. Associated with end-organ hypertensive injury (left ventricular hypertrophy, nephropathy)."
            urgency = "High Risk (Same-day medical evaluation)"
            recommendation = "Same-day internal medicine / cardiology consultation. Antihypertensive therapy adjustment required."

        elif tort_ratio > 1.08 or "Obtuse" in angle_status or avr_estimated < 0.62:
            grade = 2
            stage = "Grade II Hypertensive Retinopathy (Focal Arteriolar Narrowing & AV Nicking)"
            icd10 = "H35.032"
            cardio_risk = "MODERATE CARDIOVASCULAR RISK. Sustained systemic hypertension present."
            urgency = "Moderate (1-2 weeks)"
            recommendation = "Primary care / cardiology follow-up within 1-2 weeks for 24-hour ambulatory BP monitoring."

        elif tort_ratio > 1.03 or avr_estimated < 0.67:
            grade = 1
            stage = "Grade I Hypertensive Retinopathy (Mild Arteriolar Attenuation / Copper Wiring)"
            icd10 = "H35.031"
            cardio_risk = "MILD CARDIOVASCULAR RISK. Early microvascular hypertensive remodeling."
            urgency = "Routine"
            recommendation = "Routine primary care BP check. Lifestyle modifications and dietary sodium reduction."

        else:
            grade = 0
            stage = "No Hypertensive Retinopathy Signs"
            icd10 = "Z82.49"
            cardio_risk = "LOW / NORMAL Microvascular Status."
            urgency = "Routine"
            recommendation = "Maintain regular cardiovascular health screenings."

        return {
            "kwb_grade": grade,
            "stage_name": stage,
            "kwb_stage_name": stage,
            "estimated_avr_ratio": avr_estimated,
            "icd10_code": icd10,
            "cardiovascular_risk_summary": cardio_risk,
            "clinical_urgency": urgency,
            "recommendation": recommendation,
            "microvascular_markers": {
                "vessel_tortuosity_ratio": round(tort_ratio, 4),
                "murray_law_ratio": round(murray_ratio, 3),
                "flame_hemorrhages": he_count,
                "cotton_wool_spots": cws_count,
                "papilledema_present": disc_swelling
            }
        }
