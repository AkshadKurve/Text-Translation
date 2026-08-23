import numpy as np
import pytest
from src.preprocessing import (
    to_grayscale, denoise, enhance_contrast, resize_image, deskew, 
    preprocess_basic, preprocess_adaptive, preprocess_otsu
)

@pytest.fixture
def sample_image():
    # Create a 100x100 BGR image
    return np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)

def test_to_grayscale(sample_image):
    gray = to_grayscale(sample_image)
    assert len(gray.shape) == 2
    assert gray.shape == (100, 100)

def test_denoise(sample_image):
    gray = to_grayscale(sample_image)
    denoised = denoise(gray)
    assert denoised.shape == gray.shape

def test_enhance_contrast(sample_image):
    gray = to_grayscale(sample_image)
    enhanced = enhance_contrast(gray)
    assert enhanced.shape == gray.shape

def test_resize_image(sample_image):
    resized = resize_image(sample_image, max_size=50)
    assert max(resized.shape) == 50

def test_preprocess_basic(sample_image):
    result = preprocess_basic(sample_image)
    assert len(result.shape) == 2

def test_preprocess_adaptive(sample_image):
    result = preprocess_adaptive(sample_image)
    assert len(result.shape) == 2

def test_preprocess_otsu(sample_image):
    result = preprocess_otsu(sample_image)
    assert len(result.shape) == 2
