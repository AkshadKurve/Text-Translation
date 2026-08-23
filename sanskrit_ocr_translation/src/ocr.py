import pytesseract
import numpy as np
import torch
from src.models.ocr_model import OCRModel
from src.utils.logging_utils import get_logger
from src.segmentation import segment_lines_and_words, segment_zones, bisect_compound_character, remove_shirorekha
from src.models.cnn_model import UpperZoneCNN, MiddleZoneCNN, LowerZoneCNN, CompoundCharacterCNN, preprocess_for_cnn

logger = get_logger(__name__)

class BaselineTesseractOCR(OCRModel):
    def __init__(self, lang="san+eng"):
        self.lang = lang
        self._check_tesseract()

    def _check_tesseract(self):
        self.is_available = True
        
        # Try default Windows paths before failing
        import os
        default_paths = [
            r'C:\Program Files\Tesseract-OCR\tesseract.exe',
            r'C:\Program Files (x86)\Tesseract-OCR\tesseract.exe'
        ]
        for path in default_paths:
            if os.path.exists(path):
                pytesseract.pytesseract.tesseract_cmd = path
                break
                
        try:
            pytesseract.get_tesseract_version()
        except (pytesseract.TesseractNotFoundError, FileNotFoundError):
            logger.error("Tesseract is not installed or not in your PATH. Please install it.")
            self.is_available = False
            return
        
        try:
            available_langs = pytesseract.get_languages(config='')
            for l in self.lang.split('+'):
                if l not in available_langs:
                    logger.warning(f"Language data '{l}' might be missing in Tesseract.")
        except Exception as e:
            logger.warning(f"Could not verify available languages: {e}")

    def recognize(self, image: np.ndarray) -> dict:
        if not self.is_available:
            return {
                "text": "Error: Tesseract OCR is not installed or not in PATH. Please install it to use OCR.",
                "confidence": 0.0,
                "segments": []
            }
        
        try:
            data = pytesseract.image_to_data(image, lang=self.lang, output_type=pytesseract.Output.DICT)
            text = pytesseract.image_to_string(image, lang=self.lang)
            
            confidences = [int(c) for c in data['conf'] if c != '-1']
            avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0

            segments = []
            for i in range(len(data['text'])):
                if data['text'][i].strip():
                    segments.append({
                        "text": data['text'][i],
                        "confidence": float(data['conf'][i]),
                        "box": (data['left'][i], data['top'][i], data['width'][i], data['height'][i])
                    })

            return {
                "text": text.strip(),
                "confidence": avg_confidence / 100.0,
                "segments": segments
            }
        except Exception as e:
            logger.error(f"Tesseract OCR failed: {e}")
            return {
                "text": "",
                "confidence": 0.0,
                "segments": []
            }

class ConcurrentDeepLearningOCR(OCRModel):
    """
    Implements the concurrent deep learning framework for Sanskrit character recognition.
    """
    def __init__(self, device="cpu"):
        self.device = torch.device(device)
        self.upper_model = UpperZoneCNN().to(self.device)
        self.middle_model = MiddleZoneCNN().to(self.device)
        self.lower_model = LowerZoneCNN().to(self.device)
        self.compound_model = CompoundCharacterCNN().to(self.device)
        
        # Load trained weights for middle zone if available
        middle_weights = "models/ocr/middle_zone_cnn.pth"
        import os
        if os.path.exists(middle_weights):
            try:
                self.middle_model.load_state_dict(torch.load(middle_weights, map_location=self.device))
                logger.info("Loaded weights for MiddleZoneCNN.")
            except Exception as e:
                logger.warning(f"Failed to load weights for MiddleZoneCNN: {e}")
        
        self.upper_model.eval()
        self.middle_model.eval()
        self.lower_model.eval()
        self.compound_model.eval()
        
    def _spatial_referencing(self, upper_out, middle_out, middle_box):
        """
        Differentiates between short 'i' and long 'i' based on modifier position relative to base character.
        """
        # This is a stub for the logic proposed in the paper
        # Example logic: if modifier is to the left of shirorekha connection point -> short 'i'
        pass

    def _recognize_word(self, word_image: np.ndarray) -> str:
        zones = segment_zones(word_image)
        
        # Preprocess for CNN
        upper_tensor = preprocess_for_cnn(zones["upper"]).to(self.device)
        middle_tensor = preprocess_for_cnn(zones["middle"]).to(self.device)
        lower_tensor = preprocess_for_cnn(zones["lower"]).to(self.device)
        
        # Concurrent Inference (Parallel in framework, sequential execution here)
        with torch.no_grad():
            upper_preds = self.upper_model(upper_tensor)
            middle_preds = self.middle_model(middle_tensor)
            lower_preds = self.lower_model(lower_tensor)
            
            # Simulated confidence check for compound characters
            middle_probs = torch.softmax(middle_preds, dim=1)
            max_prob, predicted_class = torch.max(middle_probs, 1)
            
            if max_prob.item() < 0.8:
                # Median Bisection
                left_half, right_half = bisect_compound_character(zones["middle"])
                left_tensor = preprocess_for_cnn(left_half).to(self.device)
                right_tensor = preprocess_for_cnn(right_half).to(self.device)
                
                left_preds = self.compound_model(left_tensor)
                right_preds = self.middle_model(right_tensor) # assuming right half is a full character
                # Combine predictions...
        
        # Returning stub text since models are untrained
        return "[CNN_Recognized_Word]"

    def recognize(self, image: np.ndarray) -> dict:
        lines = segment_lines_and_words(image)
        recognized_text = []
        segments = []
        
        for line in lines:
            line_text = []
            for word_img in line:
                word_text = self._recognize_word(word_img)
                line_text.append(word_text)
                segments.append({
                    "text": word_text,
                    "confidence": 0.85, # Stub confidence
                    "box": (0, 0, word_img.shape[1], word_img.shape[0]) # Stub box
                })
            recognized_text.append(" ".join(line_text))
            
        return {
            "text": "\n".join(recognized_text),
            "confidence": 0.85,
            "segments": segments
        }
