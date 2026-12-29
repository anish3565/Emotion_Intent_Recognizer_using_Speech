import translator


def failing_translator(source, target):
    raise ConnectionError("service unavailable")


def test_english_text_is_returned_without_calling_the_service(monkeypatch):
    monkeypatch.setattr(translator, "GoogleTranslator", failing_translator)
    assert translator.translate_to_english("Hello", "en") == "Hello"


def test_failed_translation_is_not_passed_off_as_english(monkeypatch):
    monkeypatch.setattr(translator, "GoogleTranslator", failing_translator)
    assert translator.translate_to_english("Bonjour", "fr") is None
