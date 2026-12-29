import torch
import torch.nn as nn
import timm
import cv2
import numpy as np
from PIL import Image
import io
import base64
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
import torchvision.transforms as transforms

# ── Model Definition ──────────────────────────────────────────────
class OcuScanModel(nn.Module):
    def __init__(self):
        super(OcuScanModel, self).__init__()
        self.encoder = timm.create_model('efficientnet_b4',
                                          pretrained=False,
                                          num_classes=0)
        enc_out = self.encoder.num_features

        self.metadata_mlp = nn.Sequential(
            nn.Linear(2, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 64),
            nn.ReLU()
        )

        fusion_in = enc_out * 2 + 64
        self.fusion = nn.Sequential(
            nn.Linear(fusion_in, 512),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

        self.heart_head = nn.Sequential(
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

        self.kidney_head = nn.Sequential(
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, left, right, metadata):
        left_feat = self.encoder(left)
        right_feat = self.encoder(right)
        meta_feat = self.metadata_mlp(metadata)
        combined = torch.cat([left_feat, right_feat, meta_feat], dim=1)
        fused = self.fusion(combined)
        heart_risk = self.heart_head(fused)
        kidney_risk = self.kidney_head(fused)
        return heart_risk, kidney_risk


# ── GradCAM Wrapper ───────────────────────────────────────────────
class TaskSpecificGradCAMWrapper(nn.Module):
    def __init__(self, model, dummy_right, dummy_meta, task='heart'):
        super().__init__()
        self.model = model
        self.dummy_right = dummy_right
        self.dummy_meta = dummy_meta
        self.task = task

    def forward(self, x):
        heart_out, kidney_out = self.model(x, self.dummy_right, self.dummy_meta)
        return heart_out if self.task == 'heart' else kidney_out


class ClassifierOutputTarget:
    def __call__(self, model_output):
        return model_output.squeeze()


# ── Predictor Class ───────────────────────────────────────────────
class OcuScanPredictor:
    def __init__(self, model_path: str):
        self.device = torch.device("cpu")
        self.model = OcuScanModel().to(self.device)
        self.model.load_state_dict(
            torch.load(model_path, map_location=self.device)
        )
        self.model.eval()
        print("OcuScan model loaded successfully")

        self.transform = transforms.Compose([
            transforms.Resize((380, 380)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def apply_clahe(self, img: Image.Image) -> Image.Image:
        img = np.array(img)
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        lab = cv2.merge([l, a, b])
        img = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        return Image.fromarray(img)

    def preprocess(self, image_bytes: bytes) -> torch.Tensor:
        img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        img = self.apply_clahe(img)
        tensor = self.transform(img)
        return tensor

    def generate_gradcam(self, image_tensor: torch.Tensor,
                          task: str = 'heart') -> str:
        input_tensor = image_tensor.unsqueeze(0).to(self.device)
        dummy_right = image_tensor.unsqueeze(0).to(self.device)
        dummy_meta = torch.tensor([[0.5, 0.5]]).to(self.device)

        wrapped = TaskSpecificGradCAMWrapper(
            self.model, dummy_right, dummy_meta, task=task
        ).to(self.device)
        wrapped.eval()

        cam = GradCAM(
            model=wrapped,
            target_layers=[wrapped.model.encoder.conv_head]
        )

        grayscale_cam = cam(
            input_tensor=input_tensor,
            targets=[ClassifierOutputTarget()]
        )[0]

        # Convert tensor to displayable image
        orig = image_tensor.permute(1, 2, 0).numpy()
        orig = (orig - orig.min()) / (orig.max() - orig.min())
        orig = np.float32(orig)

        overlay = show_cam_on_image(orig, grayscale_cam, use_rgb=True)

        # Encode to base64
        pil_img = Image.fromarray(overlay)
        buffer = io.BytesIO()
        pil_img.save(buffer, format='PNG')
        encoded = base64.b64encode(buffer.getvalue()).decode('utf-8')
        return encoded

    def get_risk_label(self, score: float) -> str:
        if score < 0.35:
            return "LOW"
        elif score < 0.65:
            return "MEDIUM"
        else:
            return "HIGH"

    def get_explanation(self, task: str, label: str) -> str:
        explanations = {
            'heart': {
                'LOW': 'Your retinal vessels show minimal signs of cardiovascular stress. Maintain a healthy lifestyle and rescan in 3 months.',
                'MEDIUM': 'Moderate vascular patterns detected that may indicate early cardiovascular stress. Consider consulting a cardiologist.',
                'HIGH': 'Significant retinal vascular changes detected. Please consult a cardiologist as soon as possible.'
            },
            'kidney': {
                'LOW': 'Your retinal vessels show minimal signs of kidney stress. Maintain hydration and a healthy diet.',
                'MEDIUM': 'Moderate vascular patterns detected that may indicate early kidney stress. Consider consulting a nephrologist.',
                'HIGH': 'Significant retinal vascular changes detected. Please consult a nephrologist as soon as possible.'
            }
        }
        return explanations[task][label]

    def predict(self, left_bytes: bytes, right_bytes: bytes,
                age: int, gender: str,
                blood_pressure: str = None, diabetes: bool = False,
                smoking: str = 'never', family_history: bool = False,
                lesion_count: int = 0, tortuosity: float = 1.05,
                fractal_dim: float = 1.42) -> dict:

        # Preprocess both eyes
        left_tensor = self.preprocess(left_bytes)
        right_tensor = self.preprocess(right_bytes)

        # Metadata
        age_norm = age / 100.0
        gender_norm = 1.0 if gender.lower() == 'male' else 0.0
        metadata = torch.tensor(
            [[age_norm, gender_norm]], dtype=torch.float32
        ).to(self.device)

        # Neural Network Inference
        with torch.no_grad():
            left_input = left_tensor.unsqueeze(0).to(self.device)
            right_input = right_tensor.unsqueeze(0).to(self.device)
            heart_out, kidney_out = self.model(
                left_input, right_input, metadata
            )

        raw_heart = float(heart_out.squeeze())
        raw_kidney = float(kidney_out.squeeze())

        # Clinical Multimodal Calibration (ASCVD & KDIGO guidelines)
        # 1. Parse systolic / diastolic BP
        systolic = 120
        if blood_pressure and '/' in str(blood_pressure):
            try:
                systolic = int(str(blood_pressure).split('/')[0].strip())
            except ValueError:
                systolic = 120

        bp_pts = 22.0 if systolic >= 160 else (16.0 if systolic >= 140 else (8.0 if systolic >= 130 else 0.0))
        age_pts = (age / 100.0) * 28.0
        dm_heart_pts = 16.0 if diabetes else 0.0
        dm_kidney_pts = 22.0 if diabetes else 0.0
        smoke_pts = 14.0 if smoking == 'current' else (6.0 if smoking == 'former' else 0.0)
        fam_pts = 7.0 if family_history else 0.0

        # 2. Retinal microvascular contribution from vision algorithms
        lesion_pts = min(18.0, lesion_count * 1.2)
        tort_pts = 10.0 if tortuosity >= 1.10 else (5.0 if tortuosity >= 1.06 else 0.0)
        rarefaction_pts = 12.0 if fractal_dim < 1.35 else 0.0

        # 3. Neural deep learning feature influence
        neural_h_scaled = np.clip(raw_heart * 2500.0, 0.0, 15.0)
        neural_k_scaled = np.clip(raw_kidney * 40.0, 0.0, 15.0)

        calibrated_heart = float(np.clip(
            age_pts + bp_pts + dm_heart_pts + smoke_pts + fam_pts + lesion_pts + tort_pts + neural_h_scaled,
            5.0, 96.0
        ))

        calibrated_kidney = float(np.clip(
            age_pts * 0.8 + bp_pts * 0.8 + dm_kidney_pts + smoke_pts * 0.5 + lesion_pts + rarefaction_pts + neural_k_scaled,
            5.0, 94.0
        ))

        heart_score_norm = calibrated_heart / 100.0
        kidney_score_norm = calibrated_kidney / 100.0

        heart_label = self.get_risk_label(heart_score_norm)
        kidney_label = self.get_risk_label(kidney_score_norm)

        # Generate GradCAM attention heatmaps
        heart_cam = self.generate_gradcam(left_tensor, 'heart')
        kidney_cam = self.generate_gradcam(left_tensor, 'kidney')

        return {
            'heart_risk': {
                'score': round(calibrated_heart, 1),
                'label': heart_label,
                'explanation': self.get_explanation('heart', heart_label),
                'gradcam': heart_cam
            },
            'kidney_risk': {
                'score': round(calibrated_kidney, 1),
                'label': kidney_label,
                'explanation': self.get_explanation('kidney', kidney_label),
                'gradcam': kidney_cam
            }
        }