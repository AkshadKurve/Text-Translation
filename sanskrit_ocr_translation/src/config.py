import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    OCR_ENGINE = os.getenv("OCR_ENGINE", "tesseract")
    TRANSLATION_MODEL = os.getenv("TRANSLATION_MODEL", "baseline")
    DEVICE = os.getenv("DEVICE", "cpu")
    ENABLE_SHIROREKHA_REMOVAL = os.getenv("ENABLE_SHIROREKHA_REMOVAL", "false").lower() == "true"
    ENABLE_ZONE_SEGMENTATION = os.getenv("ENABLE_ZONE_SEGMENTATION", "false").lower() == "true"
    DEBUG = os.getenv("DEBUG", "true").lower() == "true"
    MAX_IMAGE_SIZE = int(os.getenv("MAX_IMAGE_SIZE", "2048"))

config = Config()
