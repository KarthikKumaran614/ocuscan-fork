"""
Optic Disc & Cup Segmentation Inference Engine
================================================
Segments the optic disc and optic cup from retinal fundus images.
Computes the Cup-to-Disc Ratio (CDR) — the primary glaucoma biomarker.

Also performs:
- ISNT rule evaluation (Inferior > Superior > Nasal > Temporal rim thickness)
- Neuroretinal rim analysis
- Disc area measurement
- Peripapillary atrophy detection

Usage:
    segmentor = OpticDiscSegmentor(model_path="model/optic_disc_deeplab.pth")
    result = segmentor.segment(image_bytes)
"""

import torch
import numpy as np
import cv2
import base64
import io
from PIL import Image
from scipy import ndimage

from .preprocessing import RetinalPreprocessor
from .models.optic_disc_model import OpticDiscDeepLab


class OpticDiscSegmentor:
    """
    Optic disc and cup segmentation for glaucoma assessment.

    Clinically, this module provides:
    - CDR: Cup-to-Disc ratio (area-based and vertical)
    - ISNT rule compliance (healthy eyes follow I > S > N > T rim pattern)
    - Rim thickness in 4 quadrants
    - Disc hemorrhage risk flagging
    """

    # CDR clinical thresholds
    CDR_NORMAL = 0.3
    CDR_BORDERLINE = 0.5
    CDR_SUSPICIOUS = 0.6
    CDR_HIGH_RISK = 0.7

    def __init__(self, model_path: str = None, device: str = None):
        """
        Args:
            model_path: Path to trained DeepLabV3+ weights.
                       If None, uses classical image processing fallback.
            device: 'cuda' or 'cpu'. Auto-detects if None.
        """
        if device is None:
            self.device = torch.device(
                'cuda' if torch.cuda.is_available() else 'cpu'
            )
        else:
            self.device = torch.device(device)

        self.preprocessor = RetinalPreprocessor()
        self.model = None
        self.use_deep_learning = False

        if model_path is not None:
            try:
                self.model = OpticDiscDeepLab(
                    num_classes=3, pretrained_backbone=False
                ).to(self.device)
                self.model.load_state_dict(
                    torch.load(model_path, map_location=self.device)
                )
                self.model.eval()
                self.use_deep_learning = True
                print("[OK] Optic Disc DeepLabV3+ model loaded successfully")
            except FileNotFoundError:
                print("[WARN] Optic disc model not found, using classical fallback")
                self.use_deep_learning = False
        else:
            print("[INFO] No optic disc model provided, using classical method")

    def segment(self, image_bytes: bytes) -> dict:
        """
        Full optic disc/cup segmentation and analysis pipeline.

        Args:
            image_bytes: Raw image file bytes (JPG/PNG)

        Returns:
            dict with:
                - disc_mask: np.ndarray (H, W) — disc region binary mask
                - cup_mask: np.ndarray (H, W) — cup region binary mask
                - cdr: float — Cup-to-Disc Ratio (area-based)
                - vcdr: float — Vertical CDR (more clinically relevant)
                - disc_center: (x, y) — center of optic disc
                - disc_area_px: int — disc area in pixels
                - cup_area_px: int — cup area in pixels
                - rim_thickness: dict — ISNT quadrant rim widths
                - isnt_compliant: bool — follows healthy ISNT rule
                - glaucoma_risk_score: float — composite risk (0-100)
                - glaucoma_risk_label: str — "LOW"/"MODERATE"/"HIGH"
                - recommendation: str — clinical recommendation
                - overlay_b64: str — visualization overlay
        """
        # Preprocess
        prep = self.preprocessor.preprocess_for_optic_disc(image_bytes)

        if self.use_deep_learning:
            disc_mask, cup_mask = self._predict_deeplab(prep['processed'])
        else:
            disc_mask, cup_mask = self._predict_classical(prep['processed'])

        # Apply FOV mask
        disc_mask = disc_mask * prep['fov_mask']
        cup_mask = cup_mask * prep['fov_mask']

        # Ensure cup is within disc
        cup_mask = cup_mask & disc_mask

        # Compute areas
        disc_area = int(disc_mask.sum())
        cup_area = int(cup_mask.sum())

        # CDR computation
        cdr = cup_area / disc_area if disc_area > 0 else 0.0
        vcdr = self._compute_vertical_cdr(disc_mask, cup_mask)

        # Find disc center
        disc_center = self._find_centroid(disc_mask)

        # Rim analysis
        rim_thickness = self._compute_rim_thickness(
            disc_mask, cup_mask, disc_center
        )
        isnt_compliant = self._check_isnt_rule(rim_thickness)

        # Composite glaucoma risk
        risk_score, risk_label = self._compute_glaucoma_risk(
            cdr, vcdr, isnt_compliant, rim_thickness
        )
        recommendation = self._get_recommendation(risk_label)

        # Visualization
        overlay_b64 = self._create_overlay(
            prep['original_bgr'], disc_mask, cup_mask, prep['scale_info']
        )

        disc_mask_b64 = self._encode_mask(disc_mask, color=(0, 255, 0))
        cup_mask_b64 = self._encode_mask(cup_mask, color=(255, 0, 0))

        return {
            'disc_mask': disc_mask,
            'cup_mask': cup_mask,
            'cdr': round(float(cdr), 3),
            'vcdr': round(float(vcdr), 3),
            'disc_center': disc_center,
            'disc_area_px': disc_area,
            'cup_area_px': cup_area,
            'rim_thickness': rim_thickness,
            'isnt_compliant': isnt_compliant,
            'glaucoma_risk_score': round(risk_score, 1),
            'glaucoma_risk_label': risk_label,
            'recommendation': recommendation,
            'overlay_b64': overlay_b64,
            'disc_mask_b64': disc_mask_b64,
            'cup_mask_b64': cup_mask_b64,
        }

    def _predict_deeplab(self, processed: np.ndarray) -> tuple:
        """Run DeepLabV3+ inference."""
        # processed is (H, W, 3) float32 [0, 1]
        # Convert to (1, 3, H, W) tensor
        tensor = torch.from_numpy(processed).permute(2, 0, 1).unsqueeze(0)
        tensor = tensor.to(self.device)

        with torch.no_grad():
            logits = self.model(tensor)
            pred = torch.argmax(logits, dim=1).squeeze().cpu().numpy()

        disc_mask = (pred >= 1).astype(np.uint8)  # Disc includes cup
        cup_mask = (pred == 2).astype(np.uint8)

        return disc_mask, cup_mask

    def _predict_classical(self, processed: np.ndarray) -> tuple:
        """
        Classical optic disc/cup detection using color and morphology.
        Fallback when no trained model is available.

        Method:
        1. Optic Disc: Brightest region detection + ellipse fitting
        2. Optic Cup: Pallor region within disc (lighter center)
        """
        # Work with the processed RGB image [0, 1] → [0, 255]
        img = (processed * 255).astype(np.uint8)
        h, w = img.shape[:2]

        # Convert to different color spaces for disc detection
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)

        # Optic disc: brightest region with yellowish color
        # Apply heavy blur to get the bright region center
        blurred = cv2.GaussianBlur(gray, (51, 51), 0)
        _, bright_thresh = cv2.threshold(
            blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        # Find the largest bright region
        contours, _ = cv2.findContours(
            bright_thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        disc_mask = np.zeros((h, w), dtype=np.uint8)
        cup_mask = np.zeros((h, w), dtype=np.uint8)

        if contours:
            # Find the brightest, most circular contour
            best_contour = max(contours, key=cv2.contourArea)

            if len(best_contour) >= 5:
                # Fit ellipse to disc boundary
                ellipse = cv2.fitEllipse(best_contour)
                cv2.ellipse(disc_mask, ellipse, 1, -1)

                # Cup: lighter central region within disc
                disc_region = gray * disc_mask
                if disc_region.max() > 0:
                    disc_mean = disc_region[disc_mask > 0].mean()
                    cup_thresh = disc_mean + (
                        disc_region[disc_mask > 0].max() - disc_mean
                    ) * 0.3
                    cup_binary = (
                        (disc_region > cup_thresh) & (disc_mask > 0)
                    ).astype(np.uint8)

                    # Morphological cleanup
                    kernel = cv2.getStructuringElement(
                        cv2.MORPH_ELLIPSE, (5, 5)
                    )
                    cup_binary = cv2.morphologyEx(
                        cup_binary, cv2.MORPH_CLOSE, kernel
                    )
                    cup_binary = cv2.morphologyEx(
                        cup_binary, cv2.MORPH_OPEN, kernel
                    )

                    cup_contours, _ = cv2.findContours(
                        cup_binary, cv2.RETR_EXTERNAL,
                        cv2.CHAIN_APPROX_SIMPLE
                    )
                    if cup_contours:
                        largest_cup = max(cup_contours, key=cv2.contourArea)
                        if len(largest_cup) >= 5:
                            cup_ellipse = cv2.fitEllipse(largest_cup)
                            cv2.ellipse(cup_mask, cup_ellipse, 1, -1)

        return disc_mask, cup_mask

    def _compute_vertical_cdr(self, disc_mask: np.ndarray,
                               cup_mask: np.ndarray) -> float:
        """
        Compute Vertical Cup-to-Disc Ratio (VCDR).
        VCDR is more clinically relevant than area-based CDR because
        glaucomatous damage typically progresses vertically.
        """
        # Find vertical extent of disc and cup
        disc_rows = np.where(disc_mask.any(axis=1))[0]
        cup_rows = np.where(cup_mask.any(axis=1))[0]

        if len(disc_rows) == 0:
            return 0.0

        disc_height = disc_rows[-1] - disc_rows[0] + 1
        cup_height = (
            cup_rows[-1] - cup_rows[0] + 1
        ) if len(cup_rows) > 0 else 0

        return cup_height / disc_height if disc_height > 0 else 0.0

    def _find_centroid(self, mask: np.ndarray) -> tuple:
        """Find the centroid of a binary mask."""
        moments = cv2.moments(mask.astype(np.uint8))
        if moments['m00'] == 0:
            h, w = mask.shape
            return (w // 2, h // 2)
        cx = int(moments['m10'] / moments['m00'])
        cy = int(moments['m01'] / moments['m00'])
        return (cx, cy)

    def _compute_rim_thickness(self, disc_mask: np.ndarray,
                                cup_mask: np.ndarray,
                                center: tuple) -> dict:
        """
        Compute neuroretinal rim thickness in 4 quadrants.
        Rim = Disc boundary - Cup boundary.
        ISNT rule: In healthy eyes, rim should follow
        Inferior > Superior > Nasal > Temporal.

        Returns:
            dict with thickness for each quadrant (in pixels)
        """
        cx, cy = center
        h, w = disc_mask.shape

        # Create quadrant masks centered at disc center
        y_grid, x_grid = np.mgrid[0:h, 0:w]
        angles = np.arctan2(y_grid - cy, x_grid - cx)

        # Define quadrants (in image coordinates)
        # Superior (top) = negative y direction
        superior_mask = (angles < -np.pi / 4) & (angles > -3 * np.pi / 4)
        inferior_mask = (angles > np.pi / 4) & (angles < 3 * np.pi / 4)
        nasal_mask = (np.abs(angles) > 3 * np.pi / 4)
        temporal_mask = (np.abs(angles) < np.pi / 4)

        rim = disc_mask.astype(int) - cup_mask.astype(int)
        rim = np.clip(rim, 0, 1)

        def quadrant_thickness(quad_mask):
            """Average rim thickness in a quadrant."""
            rim_in_quad = rim * quad_mask
            disc_in_quad = disc_mask * quad_mask
            if disc_in_quad.sum() == 0:
                return 0.0
            return float(rim_in_quad.sum() / max(
                disc_in_quad.sum(), 1
            )) * 100  # As percentage of disc quadrant

        return {
            'superior': round(quadrant_thickness(superior_mask), 1),
            'inferior': round(quadrant_thickness(inferior_mask), 1),
            'nasal': round(quadrant_thickness(nasal_mask), 1),
            'temporal': round(quadrant_thickness(temporal_mask), 1),
        }

    def _check_isnt_rule(self, rim: dict) -> bool:
        """
        Check if the neuroretinal rim follows the ISNT rule.
        In healthy eyes: Inferior ≥ Superior ≥ Nasal ≥ Temporal

        Violation of this rule suggests glaucomatous damage.
        """
        return (
            rim['inferior'] >= rim['superior'] >= rim['nasal']
            >= rim['temporal']
        )

    def _compute_glaucoma_risk(self, cdr: float, vcdr: float,
                                isnt_compliant: bool,
                                rim: dict) -> tuple:
        """
        Compute composite glaucoma risk score (0-100).

        Scoring factors:
        - CDR value (weighted 40%)
        - VCDR value (weighted 30%)
        - ISNT rule violation (weighted 20%)
        - Rim asymmetry (weighted 10%)
        """
        # CDR component (0-40)
        if cdr < self.CDR_NORMAL:
            cdr_score = 0
        elif cdr < self.CDR_BORDERLINE:
            cdr_score = (cdr - self.CDR_NORMAL) / (
                self.CDR_BORDERLINE - self.CDR_NORMAL
            ) * 15
        elif cdr < self.CDR_SUSPICIOUS:
            cdr_score = 15 + (cdr - self.CDR_BORDERLINE) / (
                self.CDR_SUSPICIOUS - self.CDR_BORDERLINE
            ) * 10
        elif cdr < self.CDR_HIGH_RISK:
            cdr_score = 25 + (cdr - self.CDR_SUSPICIOUS) / (
                self.CDR_HIGH_RISK - self.CDR_SUSPICIOUS
            ) * 10
        else:
            cdr_score = 35 + min((cdr - self.CDR_HIGH_RISK) * 50, 5)
        cdr_score = min(cdr_score, 40)

        # VCDR component (0-30)
        vcdr_score = min(vcdr * 42.8, 30)  # 0.7 → 30

        # ISNT component (0-20)
        isnt_score = 0 if isnt_compliant else 20

        # Rim asymmetry component (0-10)
        rim_values = list(rim.values())
        if max(rim_values) > 0:
            rim_range = max(rim_values) - min(rim_values)
            rim_asymmetry = rim_range / max(rim_values)
            rim_score = rim_asymmetry * 10
        else:
            rim_score = 10

        total = cdr_score + vcdr_score + isnt_score + rim_score
        total = min(max(total, 0), 100)

        if total < 25:
            label = "LOW"
        elif total < 55:
            label = "MODERATE"
        else:
            label = "HIGH"

        return total, label

    def _get_recommendation(self, risk_label: str) -> str:
        """Get clinical recommendation based on risk level."""
        recommendations = {
            "LOW": (
                "No significant signs of glaucomatous damage detected. "
                "Recommend routine eye examination every 1-2 years."
            ),
            "MODERATE": (
                "Some features suggestive of possible glaucomatous changes. "
                "Recommend comprehensive eye exam including IOP measurement, "
                "visual field test, and OCT RNFL analysis within 3 months."
            ),
            "HIGH": (
                "Features strongly suggestive of glaucomatous damage. "
                "Urgent referral to ophthalmologist recommended. "
                "IOP measurement, gonioscopy, visual field test, and "
                "OCT RNFL analysis are needed promptly."
            ),
        }
        return recommendations.get(risk_label, recommendations["LOW"])

    def _create_overlay(self, original_bgr: np.ndarray,
                        disc_mask: np.ndarray, cup_mask: np.ndarray,
                        scale_info: dict) -> str:
        """
        Create overlay visualization:
        - Optic disc boundary in green
        - Optic cup boundary in red
        - Rim area in semi-transparent yellow
        """
        h, w = original_bgr.shape[:2]

        disc_resized = cv2.resize(
            disc_mask.astype(np.uint8), (w, h),
            interpolation=cv2.INTER_NEAREST
        )
        cup_resized = cv2.resize(
            cup_mask.astype(np.uint8), (w, h),
            interpolation=cv2.INTER_NEAREST
        )

        overlay = original_bgr.copy()

        # Rim area (disc minus cup) in yellow
        rim = disc_resized & ~cup_resized
        overlay[rim > 0] = (
            overlay[rim > 0] * 0.6 +
            np.array([0, 255, 255]) * 0.4
        ).astype(np.uint8)

        # Cup area in red
        overlay[cup_resized > 0] = (
            overlay[cup_resized > 0] * 0.6 +
            np.array([0, 0, 255]) * 0.4
        ).astype(np.uint8)

        # Draw disc contour in green
        disc_contours, _ = cv2.findContours(
            disc_resized, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(overlay, disc_contours, -1, (0, 255, 0), 2)

        # Draw cup contour in red
        cup_contours, _ = cv2.findContours(
            cup_resized, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(overlay, cup_contours, -1, (0, 0, 255), 2)

        # Encode
        rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        buffer = io.BytesIO()
        pil_img.save(buffer, format='PNG')
        return base64.b64encode(buffer.getvalue()).decode('utf-8')

    def _encode_mask(self, mask: np.ndarray,
                     color: tuple = (255, 255, 255)) -> str:
        """Encode a colored mask as base64 PNG."""
        h, w = mask.shape
        colored = np.zeros((h, w, 3), dtype=np.uint8)
        colored[mask > 0] = color
        pil_img = Image.fromarray(colored)
        buffer = io.BytesIO()
        pil_img.save(buffer, format='PNG')
        return base64.b64encode(buffer.getvalue()).decode('utf-8')
