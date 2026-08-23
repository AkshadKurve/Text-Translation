from src.postprocess import (
    normalize_unicode, clean_ocr_text, fix_spacing, normalize_danda, postprocess_text
)

def test_normalize_unicode():
    # Test NFD to NFC conversion
    nfd_text = "क" + "\u093c" # Ka + Nukta
    nfc_text = normalize_unicode(nfd_text)
    assert nfc_text == "क़"

def test_clean_ocr_text():
    raw_text = "संस्कृतम् @#$ %^&"
    cleaned = clean_ocr_text(raw_text)
    assert cleaned == "संस्कृतम्  "

def test_fix_spacing():
    text = "Word1    Word2\n\n\nWord3"
    fixed = fix_spacing(text)
    assert fixed == "Word1 Word2\n\nWord3"

def test_normalize_danda():
    text = "वाक्यम् | अन्यत् ||"
    norm = normalize_danda(text)
    assert norm == "वाक्यम्। अन्यत्॥"
    
    text2 = "वाक्यम् ।"
    norm2 = normalize_danda(text2)
    assert norm2 == "वाक्यम्।"

def test_postprocess_text():
    raw = "संस्कृतम्   |  @#$"
    final = postprocess_text(raw)
    assert final == "संस्कृतम्।"
