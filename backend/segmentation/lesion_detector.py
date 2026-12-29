import numpy as np
import cv2
import base64
from typing import Dict, Any, List, Tuple

class LesionDetector:
    """
    Multi-Class Retinal Lesion Segmentation & Quantification Engine.
    Detects and quantifies:
      1. Microaneurysms (MAs) - Small red focal dilatations
      2. Hemorrhages (HEs) - Larger red blood pools
      3. Hard Exudates (EXs) - Bright yellow lipid deposits
      4. Cotton Wool Spots / Soft Exudates (CWS) - Bright fluffy ischemic spots
    """

    def __init__(self):
        pass

    def detect_lesions(self, image_bgr: np.ndarray, vessel_mask: np.ndarray = None, disc_mask: np.ndarray = None) -> Dict[str, Any]:
        """
        Main entry point for multi-lesion detection.
        
        Args:
            image_bgr: 3D BGR numpy array of fundus image.
            vessel_mask: Optional 2D vessel binary mask to suppress false MA/HE detections along vessels.
            disc_mask: Optional 2D optic disc binary mask to suppress bright disc regions from Exudates.
            
        Returns:
            Dict containing counts, area percentages, lesion maps, overlay image (base64), and severity.
        """
        if image_bgr is None or image_bgr.size == 0:
            return self._empty_result()

        h, w = image_bgr.shape[:2]
        green_channel = image_bgr[:, :, 1]

        # Prepare masks for exclusion, resizing if dimensions differ
        if vessel_mask is None:
            vessel_mask = np.zeros((h, w), dtype=bool)
        else:
            if vessel_mask.shape[:2] != (h, w):
                vessel_mask = cv2.resize(vessel_mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
            vessel_mask = (vessel_mask > 0)

        if disc_mask is None:
            disc_mask = np.zeros((h, w), dtype=bool)
        else:
            if disc_mask.shape[:2] != (h, w):
                disc_mask = cv2.resize(disc_mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
            disc_mask = (disc_mask > 0)

        # 1. Microaneurysms & Hemorrhages (Red Lesions)
        ma_mask, he_mask = self._detect_red_lesions(green_channel, vessel_mask)

        # 2. Hard Exudates & Soft Exudates (Bright Lesions)
        ex_mask, cws_mask = self._detect_bright_lesions(image_bgr, disc_mask)

        # Calculate Counts & Areas
        ma_count, ma_area = self._count_and_area(ma_mask)
        he_count, he_area = self._count_and_area(he_mask)
        ex_count, ex_area = self._count_and_area(ex_mask)
        cws_count, cws_area = self._count_and_area(cws_mask)

        total_pixels = h * w
        ma_pct = round((ma_area / total_pixels) * 100, 4)
        he_pct = round((he_area / total_pixels) * 100, 4)
        ex_pct = round((ex_area / total_pixels) * 100, 4)
        cws_pct = round((cws_area / total_pixels) * 100, 4)

        # Generate Colored Overlay Map
        overlay_bgr = image_bgr.copy()
        # Red Lesions: MAs (Cyan), HEs (Red)
        overlay_bgr[ma_mask] = [255, 255, 0]   # Cyan for MAs
        overlay_bgr[he_mask] = [0, 0, 255]     # Pure Red for Hemorrhages
        # Bright Lesions: Exudates (Yellow), CWS (Magenta)
        overlay_bgr[ex_mask] = [0, 255, 255]   # Bright Yellow for Exudates
        overlay_bgr[cws_mask] = [255, 0, 255]  # Magenta for Cotton Wool Spots

        # Blend original with overlay
        blended = cv2.addWeighted(image_bgr, 0.6, overlay_bgr, 0.4, 0)

        # Convert blended overlay to base64
        _, buffer = cv2.imencode(".png", blended)
        overlay_base64 = base64.b64encode(buffer).decode("utf-8")

        # ETDRS Risk Level Assessment
        lesion_risk = self._assess_etdrs_risk(ma_count, he_count, ex_count, cws_count)

        return {
            "microaneurysms_count": ma_count,
            "microaneurysms_area_pct": ma_pct,
            "hemorrhages_count": he_count,
            "hemorrhages_area_pct": he_pct,
            "hard_exudates_count": ex_count,
            "hard_exudates_area_pct": ex_pct,
            "cotton_wool_spots_count": cws_count,
            "cotton_wool_spots_area_pct": cws_pct,
            "total_lesion_count": ma_count + he_count + ex_count + cws_count,
            "lesion_risk_level": lesion_risk["level"],
            "lesion_summary": lesion_risk["summary"],
            "overlay_image_base64": f"data:image/png;base64,{overlay_base64}"
        }

    def _detect_red_lesions(self, green_channel: np.ndarray, vessel_mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Detects microaneurysms and hemorrhages in green channel."""
        # Top-hat transform to highlight dark circular structures
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        tophat = cv2.morphologyEx(cv2.bitwise_not(green_channel), cv2.MORPH_TOPHAT, kernel)

        # Threshold dark lesions
        _, thresh = cv2.threshold(tophat, 25, 255, cv2.THRESH_BINARY)
        
        # Suppress vessels
        thresh[vessel_mask] = 0

        # Segment by size: Microaneurysms (smaller than 25 px), Hemorrhages (larger than 25 px)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(thresh)

        ma_mask = np.zeros_like(thresh, dtype=bool)
        he_mask = np.zeros_like(thresh, dtype=bool)

        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if 3 <= area <= 30:
                ma_mask[labels == i] = True
            elif 30 < area <= 500:
                he_mask[labels == i] = True

        return ma_mask, he_mask

    def _detect_bright_lesions(self, image_bgr: np.ndarray, disc_mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Detects hard exudates (sharp yellow) and soft exudates (fluffy white/magenta) in HSV space."""
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
        v_channel = hsv[:, :, 2]
        s_channel = hsv[:, :, 1]

        # Hard exudates: high Value, high Saturation (Yellowish)
        _, high_val = cv2.threshold(v_channel, 200, 255, cv2.THRESH_BINARY)
        _, high_sat = cv2.threshold(s_channel, 60, 255, cv2.THRESH_BINARY)
        ex_candidate = cv2.bitwise_and(high_val, high_sat)

        # Suppress Optic Disc
        ex_candidate[disc_mask] = 0

        # Soft exudates: high Value, lower Saturation (pale white)
        _, low_sat = cv2.threshold(s_channel, 50, 255, cv2.THRESH_BINARY_INV)
        cws_candidate = cv2.bitwise_and(high_val, low_sat)
        cws_candidate[disc_mask] = 0

        # Morphological filtering by size & sharpness
        num_ex, labels_ex, stats_ex, _ = cv2.connectedComponentsWithStats(ex_candidate)
        ex_mask = np.zeros_like(v_channel, dtype=bool)
        for i in range(1, num_ex):
            if 5 <= stats_ex[i, cv2.CC_STAT_AREA] <= 400:
                ex_mask[labels_ex == i] = True

        num_cws, labels_cws, stats_cws, _ = cv2.connectedComponentsWithStats(cws_candidate)
        cws_mask = np.zeros_like(v_channel, dtype=bool)
        for i in range(1, num_cws):
            if 30 <= stats_cws[i, cv2.CC_STAT_AREA] <= 1000:
                cws_mask[labels_cws == i] = True

        return ex_mask, cws_mask

    def _count_and_area(self, mask: np.ndarray) -> Tuple[int, int]:
        """Counts connected components and total active pixels."""
        if mask is None or not np.any(mask):
            return 0, 0
        num_labels, _ = cv2.connectedComponents(mask.astype(np.uint8))
        count = max(0, num_labels - 1)
        area = int(np.sum(mask))
        return count, area

    def _assess_etdrs_risk(self, ma: int, he: int, ex: int, cws: int) -> Dict[str, str]:
        """Maps lesion counts to Early Treatment Diabetic Retinopathy Study (ETDRS) risk level."""
        if ma == 0 and he == 0 and ex == 0 and cws == 0:
            return {"level": "No Lesions Detected", "summary": "Clean fundus image without detectable vascular lesions."}
        elif ma <= 5 and he == 0 and ex == 0 and cws == 0:
            return {"level": "Mild Non-Proliferative Risk", "summary": "Isolated microaneurysms detected. Annual screening recommended."}
        elif (5 < ma <= 20) or (1 <= he <= 5) or (1 <= ex <= 5):
            return {"level": "Moderate Non-Proliferative Risk", "summary": "Multiple MAs/Exudates present. 6-month ophthalmology follow-up advised."}
        else:
            return {"level": "Severe NPDR / High Risk", "summary": "Widespread hemorrhages, cotton wool spots, or dense exudate clusters. Immediate specialist referral recommended."}

    def _empty_result(self) -> Dict[str, Any]:
        return {
            "microaneurysms_count": 0,
            "microaneurysms_area_pct": 0.0,
            "hemorrhages_count": 0,
            "hemorrhages_area_pct": 0.0,
            "hard_exudates_count": 0,
            "hard_exudates_area_pct": 0.0,
            "cotton_wool_spots_count": 0,
            "cotton_wool_spots_area_pct": 0.0,
            "total_lesion_count": 0,
            "lesion_risk_level": "No Lesions Detected",
            "lesion_summary": "No lesions detected.",
            "overlay_image_base64": ""
        }
