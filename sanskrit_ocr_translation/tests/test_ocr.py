import pytest
import numpy as np
from src.ocr import BaselineTesseractOCR

@pytest.fixture
def sample_image():
    # Create a dummy blank image
    return np.zeros((100, 100), dtype=np.uint8)

def test_ocr_fallback(sample_image):
    try:
        model = BaselineTesseractOCR(lang="eng")
        result = model.recognize(sample_image)
        assert "text" in result
        assert "confidence" in result
        assert "segments" in result
    except RuntimeError:
        pytest.skip("Tesseract not installed, skipping test.")
