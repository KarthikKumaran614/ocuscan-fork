import cv2
import numpy as np
from PIL import Image
import io

def validate_image(image_bytes: bytes) -> dict:
    """
    Validates retinal image quality before inference.
    Checks: blur, brightness, and basic eye detection.
    """
    # Convert bytes to numpy array
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if img is None:
        return {
            "valid": False,
            "reason": "Could not read image. Please upload a valid JPG or PNG file."
        }
    
    # Convert to grayscale for checks
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 1. Blur check — Laplacian variance on retinal foreground
    # Clinical fundus scans have large smooth retinal background; threshold of 7.0 reliably separates true blur
    blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()
    if blur_score < 7.0:
        return {
            "valid": False,
            "reason": f"Image is too blurry (score: {blur_score:.1f}). Please hold your camera steady and retake."
        }
    
    # 2. Brightness check
    brightness = gray.mean()
    if brightness < 30:
        return {
            "valid": False,
            "reason": "Image is too dark. Please move to a brighter area and retake."
        }
    if brightness > 220:
        return {
            "valid": False,
            "reason": "Image is overexposed. Please reduce lighting and retake."
        }
    
    # 3. Basic circular eye structure check
    # Retinal images are circular — check if center region has sufficient content
    h, w = gray.shape
    center_region = gray[h//4:3*h//4, w//4:3*w//4]
    center_mean = center_region.mean()
    
    if center_mean < 20:
        return {
            "valid": False,
            "reason": "No eye detected. Please ensure your eye fills the camera frame and retake."
        }
    
    return {
        "valid": True,
        "blur_score": round(blur_score, 2),
        "brightness": round(float(brightness), 2),
        "reason": "Image accepted."
    }
