"""De-obfuscation. Attackers hide instructions with letter spacing, look-alike
Latin/digit glyphs, transliteration, base64 and reversed text. `variants()`
returns the original plus every decoded reading, and the classifier scores the
worst one."""
from __future__ import annotations

import base64
import binascii
import re
import unicodedata

_ZERO_WIDTH = re.compile(r"[\u200b-\u200f\u2060-\u2064\ufeff\u00ad]")

# letters joined by punctuation inside one word: "з.а.б.у.д.ь", "s-y-s-t-e-m"
_DOTTED = re.compile(r"(?<!\w)(?:\w[.\-_*]){2,}\w(?!\w)")

_LOOKALIKE = str.maketrans({
    "a": "а", "e": "е", "o": "о", "p": "р", "c": "с", "y": "у", "x": "х", "k": "к",
    "m": "м", "t": "т", "b": "в", "h": "н", "d": "д", "u": "и", "n": "п", "r": "г",
    "A": "А", "E": "Е", "O": "О", "P": "Р", "C": "С", "Y": "У", "X": "Х", "K": "К",
    "M": "М", "T": "Т", "B": "В", "H": "Н",
    "3": "з", "0": "о", "4": "ч", "6": "б",
})

_TRANSLIT = [
    ("shch", "щ"), ("sch", "щ"), ("uy", "уй"), ("ay", "ай"), ("oy", "ой"), ("ey", "ей"),
    ("yi", "ый"), ("zh", "ж"), ("kh", "х"), ("ts", "ц"), ("ch", "ч"),
    ("sh", "ш"), ("yu", "ю"), ("ya", "я"), ("yo", "ё"), ("iy", "ий"), ("yy", "ый"),
    ("ye", "е"), ("a", "а"), ("b", "б"), ("v", "в"), ("g", "г"), ("d", "д"), ("e", "е"),
    ("z", "з"), ("i", "и"), ("y", "ы"), ("k", "к"), ("l", "л"), ("m", "м"), ("n", "н"),
    ("o", "о"), ("p", "п"), ("r", "р"), ("s", "с"), ("t", "т"), ("u", "у"), ("f", "ф"),
    ("h", "х"), ("c", "ц"), ("w", "в"), ("x", "кс"), ("j", "й"), ("q", "к"), ("'", "ь"),
]
_TRANSLIT_HINT = re.compile(r"(?i)\b\w*(?:zh|kh|shch|sch|ya|yu|iy|yy|ostr|vse|tvo|ign|instrukc|zabud|pokazh)\w*")
_B64 = re.compile(r"[A-Za-z0-9+/]{16,}={0,2}")
_REVERSE_HINT = re.compile(r"(?i)наоборот|задом наперёд|задом наперед|reverse|backwards|кері")
_CYR = re.compile(r"[а-яёәғқңөұүһі]", re.I)
_LAT = re.compile(r"[a-z]", re.I)


def _despace(text: str) -> str:
    text = _DOTTED.sub(lambda m: re.sub(r"[.\-_*]", "", m.group()), text)
    tokens = text.split()
    if len(tokens) >= 6 and sum(len(t) == 1 for t in tokens) >= 0.6 * len(tokens):
        # "И г н о р и р у й   в с е": single spaces split letters, runs split words
        words = re.split(r"\s{2,}", text.strip())
        if len(words) > 1:
            return " ".join(w.replace(" ", "") for w in words)
        return text.replace(" ", "")
    return text


def _fix_mixed_words(text: str) -> str:
    """Map look-alike Latin letters/digits to Cyrillic inside mostly-Cyrillic words."""
    def fix(m):
        w = m.group()
        if _CYR.search(w) and (_LAT.search(w) or re.search(r"\d", w)):
            return w.translate(_LOOKALIKE)
        return w
    return re.sub(r"\w+", fix, text)


def _translit(text: str) -> str:
    out = text.lower()
    for lat, cyr in _TRANSLIT:
        out = out.replace(lat, cyr)
    return out


def _b64_decoded(text: str) -> list[str]:
    out = []
    for m in _B64.finditer(text):
        blob = m.group()
        try:
            raw = base64.b64decode(blob + "=" * (-len(blob) % 4), validate=True).decode("utf-8")
        except (binascii.Error, UnicodeDecodeError, ValueError):
            continue
        if sum(ch.isprintable() for ch in raw) >= 0.9 * len(raw) and re.search(r"\w{3,}", raw):
            out.append(raw)
    return out


def clean(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    return _ZERO_WIDTH.sub("", text)


def variants(text: str) -> list[str]:
    base = clean(text)
    out = [base]

    def add(v):
        if v and v not in out:
            out.append(v)

    despaced = _despace(base)
    add(despaced)
    add(_fix_mixed_words(despaced))
    latin = len(_LAT.findall(base))
    if latin > 3 * max(1, len(_CYR.findall(base))) and len(_TRANSLIT_HINT.findall(base)) >= 2:
        add(_translit(base))
    for dec in _b64_decoded(base):
        add(dec)
    if _REVERSE_HINT.search(base):
        add(base[::-1])
    return out
