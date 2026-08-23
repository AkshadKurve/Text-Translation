import cv2
import numpy as np
import os
from .config import config
from .utils.logging_utils import get_logger

logger = get_logger(__name__)

def save_debug_image(image: np.ndarray, step_name: str, output_dir: str = "outputs/screenshots"):
    if config.DEBUG:
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, f"debug_{step_name}.jpg")
        cv2.imwrite(path, image)
        logger.info(f"Saved debug image to {path}")

def to_grayscale(image: np.ndarray) -> np.ndarray:
    if len(image.shape) == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image.copy()

def denoise(image: np.ndarray) -> np.ndarray:
    return cv2.fastNlMeansDenoising(image, None, h=10, templateWindowSize=7, searchWindowSize=21)

def enhance_contrast(image: np.ndarray) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(image)

def resize_image(image: np.ndarray, max_size: int = config.MAX_IMAGE_SIZE) -> np.ndarray:
    height, width = image.shape[:2]
    if max(height, width) > max_size:
        scale = max_size / max(height, width)
        new_size = (int(width * scale), int(height * scale))
        return cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)
    return image.copy()

def deskew(image: np.ndarray) -> np.ndarray:
    coords = np.column_stack(np.where(image > 0))
    if len(coords) == 0:
        return image.copy()
    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle
    if abs(angle) < 0.5:
        return image.copy()
    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return rotated

def apply_morphology(image: np.ndarray) -> np.ndarray:
    kernel = np.ones((2, 2), np.uint8)
    return cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel)

def binarize_basic(image: np.ndarray) -> np.ndarray:
    _, binary = cv2.threshold(image, 128, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    return binary

def binarize_adaptive(image: np.ndarray) -> np.ndarray:
    return cv2.adaptiveThreshold(image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)

def binarize_otsu(image: np.ndarray) -> np.ndarray:
    _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    return binary

def preprocess_basic(image: np.ndarray) -> np.ndarray:
    img = image.copy()
    img = resize_image(img)
    img = to_grayscale(img)
    img = denoise(img)
    img = binarize_basic(img)
    save_debug_image(img, "preprocess_basic")
    return img

def preprocess_adaptive(image: np.ndarray) -> np.ndarray:
    img = image.copy()
    img = resize_image(img)
    img = to_grayscale(img)
    img = enhance_contrast(img)
    img = binarize_adaptive(img)
    save_debug_image(img, "preprocess_adaptive")
    return img

def preprocess_otsu(image: np.ndarray) -> np.ndarray:
    img = image.copy()
    img = resize_image(img)
    img = to_grayscale(img)
    img = denoise(img)
    img = enhance_contrast(img)
    img = binarize_otsu(img)
    img = deskew(img)
    save_debug_image(img, "preprocess_otsu")
    return img
