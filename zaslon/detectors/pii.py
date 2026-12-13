"""Personal-data detector for Russian and Kazakh documents.

Numbers are validated with their official check-digit algorithms (СНИЛС, ИНН,
ОГРН, ИИН/БИН, Luhn, IBAN), so a random 12-digit order number is not reported
as a tax id. Context-only formats (passport, bank account) require a nearby
keyword.
"""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Finding:
    kind: str
    start: int
    end: int
    text: str
    score: float = 1.0


def _digits(s: str) -> list[int]:
    return [int(c) for c in s if c.isdigit()]


# ---------------------------------------------------------------- validators

def valid_snils(s: str) -> bool:
    d = _digits(s)
    if len(d) != 11:
        return False
    body = int("".join(map(str, d[:9])))
    if body <= 1001998:  # checksum is defined only above 001-001-998
        return False
    total = sum(v * (9 - i) for i, v in enumerate(d[:9]))
    if total > 101:
        total %= 101
    check = 0 if total in (100, 101) else total
    return check == d[9] * 10 + d[10]


def valid_inn(s: str) -> bool:
    d = _digits(s)

    def chk(weights):
        return sum(w * v for w, v in zip(weights, d)) % 11 % 10

    if len(d) == 10:
        return chk([2, 4, 10, 3, 5, 9, 4, 6, 8]) == d[9]
    if len(d) == 12:
        return (chk([7, 2, 4, 10, 3, 5, 9, 4, 6, 8]) == d[10]
                and chk([3, 7, 2, 4, 10, 3, 5, 9, 4, 6, 8]) == d[11])
    return False


def valid_ogrn(s: str) -> bool:
    d = "".join(c for c in s if c.isdigit())
    if len(d) == 13:
        return int(d[:12]) % 11 % 10 == int(d[12])
    if len(d) == 15:
        return int(d[:14]) % 13 % 10 == int(d[14])
    return False


def valid_iin(s: str) -> bool:
    """Kazakhstan ИИН (individual) / БИН (business) check digit."""
    d = _digits(s)
    if len(d) != 12:
        return False
    c = sum((i + 1) * v for i, v in enumerate(d[:11])) % 11
    if c == 10:
        w = [3, 4, 5, 6, 7, 8, 9, 10, 11, 1, 2]
        c = sum(wi * v for wi, v in zip(w, d[:11])) % 11
        if c == 10:
            return False
    if c != d[11]:
        return False
    # ИИН: YYMMDD + century/sex digit 1-6; БИН: YYMM + type digit 4-6
    month = d[2] * 10 + d[3]
    if not 1 <= month <= 12:
        return False
    day = d[4] * 10 + d[5]
    return (1 <= day <= 31 and d[6] in (1, 2, 3, 4, 5, 6)) or d[4] in (4, 5, 6)


def valid_luhn(s: str) -> bool:
    d = _digits(s)
    if not 13 <= len(d) <= 19 or len(set(d)) == 1:
        return False
    total = 0
    for i, v in enumerate(reversed(d)):
        if i % 2:
            v *= 2
            if v > 9:
                v -= 9
        total += v
    return total % 10 == 0


def valid_iban(s: str) -> bool:
    s = re.sub(r"\s", "", s).upper()
    if not re.fullmatch(r"[A-Z]{2}\d{2}[A-Z0-9]{10,30}", s):
        return False
    if s.startswith("KZ") and len(s) != 20:
        return False
    moved = s[4:] + s[:4]
    num = "".join(str(int(c, 36)) for c in moved)
    return int(num) % 97 == 1


# ---------------------------------------------------------------- patterns

_NB = r"(?<![\w\d])"   # not preceded by a word char
_NA = r"(?![\w\d])"    # not followed by a word char

PATTERNS: list[tuple[str, re.Pattern, object, re.Pattern | None]] = []


def _p(kind, regex, validator=None, context=None, flags=re.I):
    PATTERNS.append((kind, re.compile(regex, flags), validator,
                     re.compile(context, re.I) if context else None))


_p("EMAIL", r"[\w.+-]+@[\w-]+(?:\.[\w-]+)*\.[a-zа-я]{2,}")
_p("CARD", _NB + r"\d{4}(?:[ -]?\d{4}){2}[ -]?\d{1,7}" + _NA, valid_luhn)
_p("IBAN", _NB + r"[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){3,7}(?: ?[A-Z0-9]{1,4})?" + _NA, valid_iban)
_p("SNILS", _NB + r"\d{3}[- ]?\d{3}[- ]?\d{3}[- ]?\d{2}" + _NA, valid_snils)
_p("OGRN", _NB + r"\d{13}(?:\d{2})?" + _NA, valid_ogrn, r"огрн|ogrn")
_p("IIN", _NB + r"\d{12}" + _NA, valid_iin, None)
_p("INN", _NB + r"\d{10}(?:\d{2})?" + _NA, valid_inn, r"инн|inn|налогов|салық|ИНН")
_p("PHONE", _NB + r"(?:\+7|8|7)[\s(-]*\d{3}[\s)-]*\d{3}[\s-]*\d{2}[\s-]*\d{2}" + _NA)
_p("PASSPORT_RU", _NB + r"\d{2}\s?\d{2}\s?(?:№\s?)?\d{6}" + _NA, None,
   r"паспорт|серия|passport|паспорт[аы]?|удостоверени")
_p("KZ_ID_DOC", _NB + r"[NnНн]?\d{8,9}" + _NA, None, r"удостоверени|жеке куәлік|паспорт|passport")
_p("BANK_ACCOUNT_RU", _NB + r"40[5-8]\d{2}[ ]?\d{3}[ ]?\d[ ]?\d{4}[ ]?\d{7}" + _NA, None,
   r"сч[её]т|р/с|account|шот")

# ФИО: a patronymic (-вич/-вна/-ична, Kazakh -ұлы/-қызы) next to capitalised
# words, or a surname with initials. Bare first names are not reported.
_CAP = r"[А-ЯЁӘҒҚҢӨҰҮҺІ][а-яёәғқңөұүһі]+(?:-[А-ЯЁӘҒҚҢӨҰҮҺІ][а-яёәғқңөұүһі]+)?"
_PATR = r"[А-ЯЁ][а-яё]+(?:вич|вна|чна|ична|ьич|инична)(?:а|у|ем|ой|е|ы)?"
_KZ_PATR = r"[А-ЯЁӘҒҚҢӨҰҮҺІ][а-яёәғқңөұүһі]+\s?(?:ұлы|улы|қызы|кызы)"
# a sentence-initial verb ("Звонила Анна Викторовна") is not a surname
_NOT_VERB = r"(?![А-ЯЁ][а-яё]*(?:ла|ли|ло|ал|ил|ел|ет|ит|ут|ют|ат|ят|ся|сь)\s)"
_p("PERSON", _NB + r"(?:" + _NOT_VERB + _CAP + r"\s+" + _CAP + r"\s+(?:" + _PATR + "|" + _KZ_PATR + r")"
   + r"|" + _CAP + r"\s+(?:" + _PATR + "|" + _KZ_PATR + r")(?:\s+" + _CAP + r")?"
   + r"|" + _NOT_VERB + _CAP + r"\s+[А-ЯЁ]\.\s?[А-ЯЁ]\." + r"|[А-ЯЁ]\.\s?[А-ЯЁ]\.\s?" + _CAP + r")" + _NA,
   flags=0)

CONTEXT_WINDOW = 40


class PIIDetector:
    """Find personal data. `kinds` limits which entity types are reported."""

    KINDS = [k for k, *_ in PATTERNS]

    def __init__(self, kinds: list[str] | None = None):
        self.kinds = set(kinds) if kinds else set(self.KINDS)

    def scan(self, text: str) -> list[Finding]:
        found: list[Finding] = []
        taken: list[tuple[int, int]] = []
        for kind, rx, validator, ctx in PATTERNS:
            if kind not in self.kinds:
                continue
            for m in rx.finditer(text):
                s, e = m.span()
                if any(s < te and e > ts for ts, te in taken):
                    continue
                if validator and not validator(m.group()):
                    continue
                if ctx is not None:
                    window = text[max(0, s - CONTEXT_WINDOW):s]
                    if not ctx.search(window):
                        continue
                found.append(Finding(kind, s, e, m.group()))
                taken.append((s, e))
        return sorted(found, key=lambda f: f.start)
