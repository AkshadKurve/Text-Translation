from typing import Union, List
from src.models.translation_model import TranslationModel
from src.utils.logging_utils import get_logger
from deep_translator import GoogleTranslator

logger = get_logger(__name__)

class SanskritToEnglishTranslator(TranslationModel):
    def __init__(self, model_name="google_translator"):
        self.model_name = model_name
        self._load_model()

    def _load_model(self):
        try:
            self.translator = GoogleTranslator(source='sa', target='en')
            logger.info(f"Initialized translator with model: {self.model_name}")
            self.is_loaded = True
        except Exception as e:
            logger.error(f"Failed to initialize translator: {e}")
            self.is_loaded = False
            self.translator = None

    def translate(self, text: Union[str, List[str]]) -> Union[str, List[str]]:
        if not text or not self.is_loaded:
            return "" if isinstance(text, str) else []
            
        is_single = isinstance(text, str)
        texts = [text] if is_single else text
        
        results = []
        for t in texts:
            if not t.strip():
                results.append("")
                continue
            
            try:
                translated = self.translator.translate(t)
                results.append(translated)
            except Exception as e:
                logger.error(f"Translation failed for text '{t}': {e}")
                results.append(f"[Translation Error: {t}]")
            
        return results[0] if is_single else results
