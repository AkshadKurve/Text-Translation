import pytest
from src.translate import SanskritToEnglishTranslator

@pytest.fixture
def translator():
    return SanskritToEnglishTranslator()

def test_translate_empty(translator):
    assert translator.translate("") == ""
    assert translator.translate([]) == []
    assert translator.translate(["", " "]) == ["", ""]

def test_translate_single(translator):
    res = translator.translate("संस्कृतम्")
    assert "Translation Stub" in res
    assert "संस्कृतम्" in res

def test_translate_batch(translator):
    res = translator.translate(["शब्द१", "शब्द२"])
    assert len(res) == 2
    assert "शब्द१" in res[0]
    assert "शब्द२" in res[1]
