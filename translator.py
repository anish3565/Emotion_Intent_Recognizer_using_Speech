import logging

from deep_translator import GoogleTranslator


def translate_to_english(text, src_lang):
    """Return the English text, or None if the translation service fails."""
    if src_lang == "en":
        return text
    try:
        return GoogleTranslator(source=src_lang, target="en").translate(text)
    except Exception:
        logging.getLogger(__name__).warning("Translation from %s failed", src_lang, exc_info=True)
        return None
