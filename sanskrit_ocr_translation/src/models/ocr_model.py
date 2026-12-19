"""Base interface for OCR engines.

Implemented by ``BaselineTesseractOCR`` and ``ConcurrentDeepLearningOCR``
in ``src/ocr.py``.
"""

from abc import ABC, abstractmethod

import numpy as np


class OCRModel(ABC):
    """Common interface every OCR engine in this project follows."""

    @abstractmethod
    def recognize(self, image: np.ndarray) -> dict:
        """Recognize text in ``image``.

        Returns a dict with at least:
            text: the recognized text as a string
            confidence: average confidence as a float between 0 and 1
            segments: list of per-segment dicts (text, confidence, box)
        """
        raise NotImplementedError
