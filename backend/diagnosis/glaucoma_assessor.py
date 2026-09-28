import numpy as np
from typing import Dict, Any

class GlaucomaAssessor:
    """
    Comprehensive Glaucoma Suspect Evaluator.
    Integrates Optic Disc & Cup structural parameters (CDR, VCDR, ISNT rule compliance),
    neuroretinal rim asymmetry, and structural features to provide a clinical risk tier.
    """

    def __init__(self):
        pass

    def evaluate(self, optic_disc_data: Dict[str, Any], ai_prob_glaucoma: float = None) -> Dict[str, Any]:
        """
        Evaluates glaucoma risk from optic nerve head morphometrics.
        
        Args:
            optic_disc_data: Output dictionary from OpticDiscSegmentor.
            ai_prob_glaucoma: Optional deep learning probability output for glaucoma.
            
        Returns:
            Dict containing CDR, ISNT compliance, Risk Score, Diagnosis Category, and ICD-10 code.
        """
        cdr = optic_disc_data.get("cup_to_disc_ratio", 0.40)
        vcdr = optic_disc_data.get("vertical_cdr", 0.40)
        isnt_viol = optic_disc_data.get("isnt_rule_violations", 0)
        isnt_compliant = optic_disc_data.get("isnt_rule_compliant", True)
        rim_asymmetry = optic_disc_data.get("rim_asymmetry_index", 0.0)
        disc_area = optic_disc_data.get("disc_area_px", 10000)

        # Composite Glaucoma Risk Calculation (0.0 to 100.0)
        cdr_score = max(0.0, (cdr - 0.4) / 0.4 * 40.0) if cdr > 0.4 else 0.0
        vcdr_score = max(0.0, (vcdr - 0.4) / 0.4 * 30.0) if vcdr > 0.4 else 0.0
        isnt_score = isnt_viol * 10.0
        asym_score = min(20.0, rim_asymmetry * 50.0)

        composite_risk = cdr_score + vcdr_score + isnt_score + asym_score

        if ai_prob_glaucoma is not None:
            composite_risk = (composite_risk * 0.5) + (ai_prob_glaucoma * 100.0 * 0.5)

        composite_risk = float(np.clip(composite_risk, 0.0, 100.0))

        # Risk Classification & Clinical Triage
        if composite_risk < 20.0 and cdr < 0.50:
            category = "Normal Optic Nerve Head"
            risk_tier = "Low Risk"
            icd10 = "H40.00"
            confidence = 0.94
            recommendation = "Standard annual glaucoma screening. Intraocular pressure (IOP) check advised."
            urgency = "Routine"

        elif composite_risk < 45.0 or (0.50 <= cdr < 0.65):
            category = "Glaucoma Suspect (Mild / Physiological Cupping)"
            risk_tier = "Moderate Risk"
            icd10 = "H40.019"
            confidence = 0.86
            recommendation = "Obtain baseline Visual Field (Humphrey Perimetry) and OCT Retinal Nerve Fiber Layer (RNFL) scan. Re-evaluate IOP within 3 months."
            urgency = "Moderate"

        elif composite_risk < 75.0 or (0.65 <= cdr < 0.80) or isnt_viol >= 2:
            category = "Moderate Open-Angle Glaucoma"
            risk_tier = "High Risk"
            icd10 = "H40.1192"
            confidence = 0.89
            recommendation = "Comprehensive glaucoma specialist evaluation within 2 weeks. Initiate IOP-lowering topical therapy (e.g. prostaglandin analogs) if IOP is elevated."
            urgency = "Elevated"

        else:
            category = "Advanced / Severe Glaucomatous Optic Neuropathy"
            risk_tier = "Critical Risk"
            icd10 = "H40.1193"
            confidence = 0.92
            recommendation = "URGENT glaucoma specialist referral within 24-48 hours. High risk of irreversible visual field loss. Evaluate for laser trabeculoplasty or surgical intervention."
            urgency = "Critical / Urgent"

        return {
            "cup_to_disc_ratio": round(cdr, 3),
            "vertical_cup_to_disc_ratio": round(vcdr, 3),
            "isnt_rule_compliant": isnt_compliant,
            "isnt_violations_count": isnt_viol,
            "rim_asymmetry_index": round(rim_asymmetry, 3),
            "composite_glaucoma_risk_score": round(composite_risk, 1),
            "diagnosis_category": category,
            "risk_tier": risk_tier,
            "icd10_code": icd10,
            "confidence": confidence,
            "clinical_urgency": urgency,
            "recommendation": recommendation
        }
