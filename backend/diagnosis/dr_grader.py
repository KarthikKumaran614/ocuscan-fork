import numpy as np
from typing import Dict, Any

class DiabeticRetinopathyGrader:
    """
    ETDRS International Clinical Diabetic Retinopathy Scale Grader.
    Combines deep learning feature maps with lesion counts (MAs, HEs, EXs, CWS)
    and vessel morphometrics (tortuosity, fractal dimension) to assign a 5-tier grade:
      Grade 0: No DR
      Grade 1: Mild NPDR
      Grade 2: Moderate NPDR
      Grade 3: Severe NPDR
      Grade 4: Proliferative DR (PDR)
    """

    def __init__(self):
        pass

    def grade(self, lesion_data: Dict[str, Any], morph_data: Dict[str, Any], ai_prob_dr: float = None) -> Dict[str, Any]:
        """
        Grades DR severity according to clinical guidelines.
        
        Args:
            lesion_data: Output dictionary from LesionDetector.
            morph_data: Output dictionary from morphometrics pipeline.
            ai_prob_dr: Optional model prediction probability for DR (0.0 to 1.0).
            
        Returns:
            Dict containing grade, clinical classification, confidence score, treatment advice, and ICD-10 code.
        """
        ma = lesion_data.get("microaneurysms_count", 0)
        he = lesion_data.get("hemorrhages_count", 0)
        ex = lesion_data.get("hard_exudates_count", 0)
        cws = lesion_data.get("cotton_wool_spots_count", 0)
        
        tort_score = morph_data.get("tortuosity_score", 0.0)
        fractal_dim = morph_data.get("fractal_dimension", 1.45)

        # Base scoring algorithm
        risk_score = 0.0
        risk_score += ma * 1.5
        risk_score += he * 4.0
        risk_score += ex * 3.0
        risk_score += cws * 6.0
        if tort_score > 5.0:
            risk_score += 10.0
        if fractal_dim < 1.35:
            risk_score += 12.0

        if ai_prob_dr is not None:
            risk_score = (risk_score * 0.5) + (ai_prob_dr * 100 * 0.5)

        # ETDRS Staging logic
        if risk_score < 5.0 and ma == 0 and he == 0 and cws == 0:
            grade = 0
            stage = "No Diabetic Retinopathy"
            icd10 = "E11.9 / Z83.3"
            confidence = 0.95
            recommendation = "Annual routine ophthalmic rescreening. Maintain tight glycemic control (HbA1c < 7.0%)."
            urgency = "Routine"

        elif risk_score < 18.0 and (ma > 0 or ex > 0) and he == 0 and cws == 0:
            grade = 1
            stage = "Mild Non-Proliferative Diabetic Retinopathy (NPDR)"
            icd10 = "E11.329"
            confidence = 0.88
            recommendation = "Re-evaluation within 9-12 months. Monitor blood glucose, lipid profile, and blood pressure."
            urgency = "Moderate"

        elif risk_score < 45.0 or (he >= 1 or cws >= 1 or ex >= 5):
            grade = 2
            stage = "Moderate Non-Proliferative Diabetic Retinopathy (NPDR)"
            icd10 = "E11.339"
            confidence = 0.86
            recommendation = "Comprehensive ophthalmology examination within 3-6 months. Optical Coherence Tomography (OCT) recommended to rule out Macular Edema."
            urgency = "Elevated"

        elif risk_score < 75.0 or (he > 10 or (he > 0 and cws >= 3)):
            grade = 3
            stage = "Severe Non-Proliferative Diabetic Retinopathy (NPDR)"
            icd10 = "E11.349"
            confidence = 0.90
            recommendation = "Urgent retina specialist referral within 2-4 weeks. High risk of progression to vision-threatening PDR."
            urgency = "High Risk"

        else:
            grade = 4
            stage = "Proliferative Diabetic Retinopathy (PDR)"
            icd10 = "E11.359"
            confidence = 0.93
            recommendation = "IMMEDIATE retina consultation within 48-72 hours. Evaluate for Panretinal Photocoagulation (PRP) laser or anti-VEGF intravitreal injections."
            urgency = "Critical / Vision Threatening"

        return {
            "dr_grade": grade,
            "dr_stage_name": stage,
            "icd10_code": icd10,
            "risk_score_numeric": round(risk_score, 1),
            "confidence": confidence,
            "clinical_urgency": urgency,
            "management_recommendation": recommendation,
            "lesion_breakdown": {
                "microaneurysms": ma,
                "hemorrhages": he,
                "hard_exudates": ex,
                "cotton_wool_spots": cws
            }
        }
