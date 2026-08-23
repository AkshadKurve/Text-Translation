import unicodedata
import re

def normalize_unicode(text: str) -> str:
    """Normalize Unicode characters to NFC form."""
    if not text:
        return ""
    return unicodedata.normalize('NFC', text)

def clean_ocr_text(text: str) -> str:
    """Remove common OCR artifacts."""
    if not text:
        return ""
    # Remove unwanted non-Devanagari/punctuation artifacts
    cleaned = re.sub(r'[^\w\s\u0900-\u097F।॥.,?!-]', '', text)
    return cleaned

def fix_spacing(text: str) -> str:
    """Fix excessive spaces or newlines."""
    if not text:
        return ""
    text = re.sub(r' {2,}', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()

def normalize_danda(text: str) -> str:
    """Normalize full stops (dandas).
    In Devanagari, '।' (U+0964) is a single danda and '॥' (U+0965) is a double danda.
    Sometimes OCR interprets them as '|' or '||'.
    """
    if not text:
        return ""
    text = text.replace('||', '॥')
    text = text.replace('|', '।')
    # Remove space before danda
    text = re.sub(r'\s+।', '।', text)
    text = re.sub(r'\s+॥', '॥', text)
    return text

def remove_invalid_characters(text: str) -> str:
    """Remove arbitrary invalid characters that shouldn't appear in the output."""
    if not text:
        return ""
    return clean_ocr_text(text)

def postprocess_text(text: str) -> str:
    """Run all post-processing steps on the text."""
    if not text:
        return ""
    text = normalize_unicode(text)
    text = clean_ocr_text(text)
    text = normalize_danda(text)
    text = fix_spacing(text)
    return text
