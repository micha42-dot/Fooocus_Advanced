import translators
from functools import lru_cache


@lru_cache(maxsize=32)
def _translate(text):
    return translators.translate_text(text, to_language='en')


def translate2en(text, element):
    if not text:
        return text

    try:
        # Exceptions must reach lru_cache so a temporary failure is never cached.
        result = _translate(text)
        print(f'[Parameters] Translated {element}: {result}')
        return result
    except Exception as e:
        print(f'[Parameters] Error during translation of {element}: {e}')
        return text
