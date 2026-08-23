import os
from PIL import Image
import numpy as np

def load_image(image_path: str) -> np.ndarray:
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found at {image_path}")
    image = Image.open(image_path)
    return np.array(image)

def save_image(image: np.ndarray, save_path: str):
    img = Image.fromarray(image)
    img.save(save_path)
